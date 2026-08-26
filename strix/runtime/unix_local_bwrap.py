"""Mandatory Bubblewrap confinement for the source-only ``unix_local`` backend."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import io
import json
import logging
import os
import re
import shutil
import signal
import socket
import stat
import struct
import subprocess  # nosec B404
import sys
import tempfile
import termios
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from agents.sandbox.errors import (
    ExecTimeoutError,
    ExecTransportError,
    InvalidManifestPathError,
    WorkspaceArchiveReadError,
    WorkspaceArchiveWriteError,
    WorkspaceReadNotFoundError,
    WorkspaceRootNotFoundError,
)
from agents.sandbox.sandboxes.unix_local import (
    UnixLocalSandboxClient,
    UnixLocalSandboxSession,
    UnixLocalSandboxSessionState,
    _UnixPtyProcessEntry,  # pyright: ignore[reportPrivateUsage] - pinned SDK contract.
)
from agents.sandbox.session.base_sandbox_session import BaseSandboxSession
from agents.sandbox.session.pty_types import (
    PTY_PROCESSES_WARNING,
    PtyExecUpdate,
    allocate_pty_process_id,
    clamp_pty_yield_time_ms,
)
from agents.sandbox.session.sandbox_session import SandboxSession
from agents.sandbox.session.workspace_payloads import coerce_write_payload
from agents.sandbox.types import ExecResult


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from agents.run_config import SandboxArchiveLimits
    from agents.sandbox.files import FileEntry
    from agents.sandbox.session.manager import Instrumentation
    from agents.sandbox.session.sandbox_session_state import SandboxSessionState
    from agents.sandbox.types import User


_BWRAP_PATH = Path("/opt/purple-loop/toolchain/bin/bwrap")
_TOOLCHAIN_ROOT = Path("/opt/purple-loop/toolchain")
_VIRTUAL_WORKSPACE_ROOT = Path("/workspace")
_RUNTIME_ROOT = Path("/usr")
# This names a fresh in-namespace tmpfs, not host temporary storage.
_SANDBOX_TMP = "/tmp"  # noqa: S108  # nosec B108
_SANDBOX_HOME = f"{_SANDBOX_TMP}/home"
_SYSTEM_FILES = (
    Path("/etc/ld.so.cache"),
    Path("/etc/ssl/certs/ca-certificates.crt"),
)
_HIDDEN_HOST_IDENTITY_FILES = (
    "/etc/passwd",
    "/etc/group",
    "/etc/nsswitch.conf",
)
_NAMESPACE_NAMES = ("user", "mnt", "pid", "net", "ipc", "uts", "cgroup")
_FIXED_ENV: dict[str, str] = {
    "HOME": _SANDBOX_HOME,
    "PATH": "/opt/purple-loop/toolchain/bin:/usr/bin:/bin",
    "TMPDIR": _SANDBOX_TMP,
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "TERM": "dumb",
    "TZ": "UTC",
    "PWD": str(_VIRTUAL_WORKSPACE_ROOT),
    "PYTHONUNBUFFERED": "1",
    "SEMGREP_SEND_METRICS": "off",
    "SEMGREP_ENABLE_VERSION_CHECK": "0",
    "TRIVY_OFFLINE_SCAN": "true",
    "TRIVY_SKIP_DB_UPDATE": "true",
}
_ALLOWED_MANIFEST_ENV = {"PYTHONUNBUFFERED": "1"}
_OWNED_WORKSPACE_NAME = re.compile(r"sandbox-local-[A-Za-z0-9_-]+\Z")
_PROBE_TIMEOUT_SECONDS = 10
_PROCESS_TEARDOWN_TIMEOUT_SECONDS = 5
logger = logging.getLogger(__name__)

# Classic BPF/seccomp constants. The filter supports only the two architectures
# provisioned by Purple Loop and kills an unexpected ABI before agent code runs.
_BPF_LD_W_ABS = 0x20
_BPF_JMP_JEQ_K = 0x15
_BPF_JMP_JGE_K = 0x35
_BPF_RET_K = 0x06
_SECCOMP_RET_KILL_PROCESS = 0x80000000
_SECCOMP_RET_ERRNO = 0x00050000
_SECCOMP_RET_ALLOW = 0x7FFF0000
_AUDIT_ARCH_X86_64 = 0xC000003E
_AUDIT_ARCH_AARCH64 = 0xC00000B7
_SECCOMP_DATA_NR_OFFSET = 0
_SECCOMP_DATA_ARCH_OFFSET = 4
_SECCOMP_DATA_ARG0_OFFSET = 16
_X86_64_SOCKET = 41
_X86_64_SOCKETPAIR = 53
_AARCH64_SOCKET = 198
_AARCH64_SOCKETPAIR = 199
_IO_URING_SETUP = 425
_X32_SYSCALL_BIT = 0x40000000
_ALLOWED_SOCKET_FAMILIES = (1, 2, 10)  # AF_UNIX, AF_INET, AF_INET6
_F_ADD_SEALS = 1033
_F_GET_SEALS = 1034
_F_SEAL_SEAL = 0x0001
_F_SEAL_SHRINK = 0x0002
_F_SEAL_GROW = 0x0004
_F_SEAL_WRITE = 0x0008
_PROBE_SCRIPT = r"""
import errno
import json
import os
import socket
import subprocess
import sys

host_workspace = sys.argv[1]
namespaces = {
    name: os.stat(f"/proc/self/ns/{name}").st_ino
    for name in ("user", "mnt", "pid", "net", "ipc", "uts", "cgroup")
}
with open("/proc/net/dev", encoding="utf-8") as stream:
    interfaces = sorted(
        line.split(":", 1)[0].strip()
        for line in stream.readlines()[2:]
        if ":" in line
    )
with open("/proc/net/route", encoding="utf-8") as stream:
    default_route = any(
        fields[1] == "00000000"
        for line in stream.readlines()[1:]
        if len(fields := line.split()) >= 2
    )
with open("/proc/self/status", encoding="ascii") as stream:
    status = {
        name: value.strip()
        for line in stream
        if ":" in line
        for name, value in (line.split(":", 1),)
    }
workspace_stat = os.stat("/workspace")
home_stat = os.stat("/tmp/home")
try:
    with open("/etc/ssl/certs/ca-certificates.crt", "rb") as stream:
        ca_bundle_readable_nonempty = bool(stream.read(1))
except OSError:
    ca_bundle_readable_nonempty = False
try:
    with open("/.strix-bwrap-probe", "x", encoding="utf-8") as stream:
        stream.write("root\n")
    synthetic_root_write_errno = 0
except OSError as exc:
    synthetic_root_write_errno = exc.errno or -1
with open("/workspace/.strix-bwrap-probe", "w", encoding="utf-8") as stream:
    stream.write("workspace\n")
with open("/tmp/.strix-bwrap-probe", "w", encoding="utf-8") as stream:
    stream.write("tmp\n")
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.settimeout(0.25)
try:
    external_connect = sock.connect_ex(("1.1.1.1", 53))
finally:
    sock.close()
try:
    vsock = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
    vsock.close()
    vsock_socket_errno = 0
except OSError as exc:
    vsock_socket_errno = exc.errno or -1
print(json.dumps({
    "env": dict(os.environ),
    "namespaces": namespaces,
    "interfaces": interfaces,
    "default_route": default_route,
    "external_connect": external_connect,
    "vsock_socket_errno": vsock_socket_errno,
    "privileges_dropped": (
        status.get("NoNewPrivs") == "1"
        and all(
            int(status.get(name, "1"), 16) == 0
            for name in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb")
        )
        and not os.getgroups()
    ),
    "hostname_fixed": socket.gethostname() == "strix-source-only",
    "forbidden_paths_hidden": all(
        not os.path.exists(path)
        for path in (
            "/home",
            "/root",
            "/run",
            "/var",
            "/opt/purple-loop/attestations",
        )
    ),
    "host_identity_files_hidden": all(
        not os.path.exists(path)
        for path in ("/etc/passwd", "/etc/group", "/etc/nsswitch.conf")
    ) and all(
        not subprocess.run(
            ["/usr/bin/getent", database],
            check=False,
            capture_output=True,
        ).stdout
        for database in ("passwd", "group")
    ),
    "host_workspace_hidden": not os.path.exists(host_workspace),
    "ca_bundle_readable_nonempty": ca_bundle_readable_nonempty,
    "synthetic_root_read_only": bool(os.statvfs("/").f_flag & os.ST_RDONLY),
    "synthetic_root_write_errno": synthetic_root_write_errno,
    "runtime_read_only": bool(os.statvfs("/usr").f_flag & os.ST_RDONLY),
    "toolchain_read_only": bool(
        os.statvfs("/opt/purple-loop/toolchain").f_flag & os.ST_RDONLY
    ),
    "workspace_private": (
        workspace_stat.st_uid == os.getuid()
        and workspace_stat.st_gid == os.getgid()
        and workspace_stat.st_mode & 0o777 == 0o700
    ),
    "home_private": home_stat.st_mode & 0o777 == 0o700,
    "workspace_written": os.path.isfile("/workspace/.strix-bwrap-probe"),
    "tmp_written": os.path.isfile("/tmp/.strix-bwrap-probe"),
}, sort_keys=True))
""".strip()


def _encode_seccomp_instructions(
    instructions: list[tuple[int, int, int, int | tuple[int, str]]],
    labels: dict[str, int],
) -> bytes:
    encoded = bytearray()
    for index, (code, true_offset, false_offset, raw_value) in enumerate(instructions):
        encoded_true_offset = true_offset
        encoded_value = raw_value
        if isinstance(raw_value, tuple):
            compare_value, target = raw_value
            target_index = labels[target]
            encoded_true_offset = target_index - index - 1
            if not 0 <= encoded_true_offset <= 255:
                raise RuntimeError("The unix_local seccomp program has an invalid jump.")
            encoded_value = compare_value
        if not isinstance(encoded_value, int):
            raise TypeError("The unix_local seccomp program has an invalid value.")
        encoded.extend(
            struct.pack("=HBBI", code, encoded_true_offset, false_offset, encoded_value),
        )
    return bytes(encoded)


def _seccomp_filter_bytes() -> bytes:
    instructions: list[tuple[int, int, int, int | tuple[int, str]]] = []
    labels: dict[str, int] = {}

    def label(name: str) -> None:
        labels[name] = len(instructions)

    def load(offset: int) -> None:
        instructions.append((_BPF_LD_W_ABS, 0, 0, offset))

    def jump(value: int, target: str) -> None:
        instructions.append((_BPF_JMP_JEQ_K, 0, 0, (value, target)))

    def jump_greater_or_equal(value: int, target: str) -> None:
        instructions.append((_BPF_JMP_JGE_K, 0, 0, (value, target)))

    def result(value: int) -> None:
        instructions.append((_BPF_RET_K, 0, 0, value))

    load(_SECCOMP_DATA_ARCH_OFFSET)
    jump(_AUDIT_ARCH_X86_64, "x86_64")
    jump(_AUDIT_ARCH_AARCH64, "aarch64")
    result(_SECCOMP_RET_KILL_PROCESS)

    label("x86_64")
    load(_SECCOMP_DATA_NR_OFFSET)
    jump_greater_or_equal(_X32_SYSCALL_BIT, "deny")
    jump(_X86_64_SOCKET, "socket")
    jump(_X86_64_SOCKETPAIR, "socketpair")
    jump(_IO_URING_SETUP, "deny")
    result(_SECCOMP_RET_ALLOW)

    label("aarch64")
    load(_SECCOMP_DATA_NR_OFFSET)
    jump(_AARCH64_SOCKET, "socket")
    jump(_AARCH64_SOCKETPAIR, "socketpair")
    jump(_IO_URING_SETUP, "deny")
    result(_SECCOMP_RET_ALLOW)

    label("socket")
    load(_SECCOMP_DATA_ARG0_OFFSET)
    for family in _ALLOWED_SOCKET_FAMILIES:
        jump(family, "allow")
    result(_SECCOMP_RET_ERRNO | errno.EAFNOSUPPORT)

    label("socketpair")
    load(_SECCOMP_DATA_ARG0_OFFSET)
    jump(socket.AF_UNIX, "allow")
    result(_SECCOMP_RET_ERRNO | errno.EAFNOSUPPORT)

    label("deny")
    result(_SECCOMP_RET_ERRNO | errno.EPERM)
    label("allow")
    result(_SECCOMP_RET_ALLOW)
    return _encode_seccomp_instructions(instructions, labels)


def _populate_and_seal_seccomp_fd(fd: int) -> None:
    policy = _seccomp_filter_bytes()
    if os.write(fd, policy) != len(policy):
        raise OSError("short write while creating the seccomp policy")
    os.lseek(fd, 0, os.SEEK_SET)
    seals = _F_SEAL_SEAL | _F_SEAL_SHRINK | _F_SEAL_GROW | _F_SEAL_WRITE
    fcntl.fcntl(fd, _F_ADD_SEALS, seals)
    if fcntl.fcntl(fd, _F_GET_SEALS) != seals:
        raise OSError("the seccomp policy memfd was not fully sealed")


def _create_sealed_seccomp_fd() -> int:
    required = (
        "memfd_create",
        "MFD_CLOEXEC",
        "MFD_ALLOW_SEALING",
    )
    if any(not hasattr(os, name) for name in required):
        raise ValueError("The unix_local runtime requires sealed Linux memfd support.")
    fd = int(
        os.memfd_create(  # type: ignore[attr-defined]
            "strix-source-only-seccomp",
            os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING,  # type: ignore[attr-defined]
        )
    )
    try:
        _populate_and_seal_seccomp_fd(fd)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _trusted_root_owned_path(
    path: Path,
    *,
    regular_file: bool,
    exact_mode: int | None = None,
) -> os.stat_result:
    """Validate one fixed host runtime path without following a symlink."""
    _validate_trusted_ancestor_chain(path.parent if regular_file else path)
    try:
        path_stat = path.lstat()
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"Required unix_local runtime path is unavailable: {path}: {exc}") from exc
    expected_type = stat.S_ISREG if regular_file else stat.S_ISDIR
    mode = stat.S_IMODE(path_stat.st_mode)
    if (
        stat.S_ISLNK(path_stat.st_mode)
        or not expected_type(path_stat.st_mode)
        or resolved != path
        or path_stat.st_uid != 0
        or path_stat.st_gid != 0
        or mode & 0o022
        or (regular_file and path_stat.st_nlink != 1)
        or (exact_mode is not None and mode != exact_mode)
    ):
        expected = f"mode {exact_mode:04o}" if exact_mode is not None else "non-writable"
        raise ValueError(
            f"Required unix_local runtime path must be canonical, root-owned, and {expected}: "
            f"{path}",
        )
    return path_stat


def _validate_trusted_ancestor_chain(path: Path) -> None:
    """Require every directory from filesystem root through ``path`` to be trusted."""
    for candidate in reversed((path, *path.parents)):
        try:
            candidate_stat = candidate.lstat()
            resolved = candidate.resolve(strict=True)
        except OSError as exc:
            raise ValueError(
                f"Required unix_local runtime ancestor is unavailable: {candidate}: {exc}",
            ) from exc
        if (
            stat.S_ISLNK(candidate_stat.st_mode)
            or not stat.S_ISDIR(candidate_stat.st_mode)
            or resolved != candidate
            or candidate_stat.st_uid != 0
            or candidate_stat.st_gid != 0
            or stat.S_IMODE(candidate_stat.st_mode) & 0o022
        ):
            raise ValueError(
                "Required unix_local runtime ancestors must be canonical, root-owned, and "
                f"non-writable: {candidate}",
            )


def _validate_bwrap_host_paths() -> None:
    _trusted_root_owned_path(_TOOLCHAIN_ROOT, regular_file=False)
    bwrap_stat = _trusted_root_owned_path(
        _BWRAP_PATH,
        regular_file=True,
        exact_mode=0o555,
    )
    if bwrap_stat.st_mode & (stat.S_ISUID | stat.S_ISGID):
        raise ValueError("The unix_local Bubblewrap executable must not be setuid or setgid.")
    _trusted_root_owned_path(_RUNTIME_ROOT, regular_file=False)
    for path in _SYSTEM_FILES:
        _trusted_root_owned_path(path, regular_file=True)


def build_bwrap_command(
    *,
    workspace_root: Path,
    command_parts: list[str],
    seccomp_fd: int,
) -> list[str]:
    """Wrap one agent command in the fixed source-only Bubblewrap boundary."""
    command = [
        str(_BWRAP_PATH),
        "--die-with-parent",
        "--new-session",
        "--unshare-user",
        "--unshare-pid",
        "--unshare-net",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-cgroup",
        "--disable-userns",
        "--assert-userns-disabled",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--seccomp",
        str(seccomp_fd),
    ]
    for name, value in _FIXED_ENV.items():
        command.extend(("--setenv", name, value))
    command.extend(
        (
            "--hostname",
            "strix-source-only",
            "--ro-bind",
            str(_RUNTIME_ROOT),
            "/usr",
            "--dir",
            "/opt",
            "--dir",
            "/opt/purple-loop",
            "--ro-bind",
            str(_TOOLCHAIN_ROOT),
            str(_TOOLCHAIN_ROOT),
            "--dir",
            "/etc",
            "--dir",
            "/etc/ssl",
            "--dir",
            "/etc/ssl/certs",
        ),
    )
    for path in _SYSTEM_FILES:
        command.extend(("--ro-bind", str(path), str(path)))
    command.extend(
        (
            "--symlink",
            "usr/bin",
            "/bin",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib64",
            "/lib64",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            _SANDBOX_TMP,
            "--chmod",
            "1777",
            _SANDBOX_TMP,
            "--dir",
            _SANDBOX_HOME,
            "--chmod",
            "0700",
            _SANDBOX_HOME,
            "--bind",
            str(workspace_root),
            str(_VIRTUAL_WORKSPACE_ROOT),
            "--remount-ro",
            "/",
            "--chdir",
            str(_VIRTUAL_WORKSPACE_ROOT),
            "--",
            *command_parts,
        ),
    )
    return command


def _namespace_inodes() -> dict[str, int]:
    try:
        return {name: Path(f"/proc/self/ns/{name}").stat().st_ino for name in _NAMESPACE_NAMES}
    except OSError as exc:
        raise ValueError(f"Unable to inspect the unix_local parent namespaces: {exc}") from exc


def _validate_probe_payload(payload: object, *, parent_namespaces: dict[str, int]) -> None:
    if not isinstance(payload, dict):
        raise TypeError("The unix_local Bubblewrap probe returned a non-object result.")
    probe = cast("dict[str, object]", payload)
    raw_namespaces = probe.get("namespaces")
    if not isinstance(raw_namespaces, dict):
        raise TypeError("The unix_local Bubblewrap probe returned invalid namespaces.")
    namespaces = cast("dict[object, object]", raw_namespaces)
    if set(namespaces) != set(_NAMESPACE_NAMES):
        raise ValueError("The unix_local Bubblewrap probe omitted required namespaces.")
    if any(
        not isinstance(namespaces.get(name), int) or namespaces[name] == parent_namespaces[name]
        for name in _NAMESPACE_NAMES
    ):
        raise ValueError("The unix_local Bubblewrap probe did not enter fresh namespaces.")
    expected = {
        "env": _FIXED_ENV,
        "interfaces": ["lo"],
        "default_route": False,
        "privileges_dropped": True,
        "hostname_fixed": True,
        "forbidden_paths_hidden": True,
        "host_identity_files_hidden": True,
        "host_workspace_hidden": True,
        "ca_bundle_readable_nonempty": True,
        "synthetic_root_read_only": True,
        "synthetic_root_write_errno": errno.EROFS,
        "runtime_read_only": True,
        "toolchain_read_only": True,
        "workspace_private": True,
        "home_private": True,
        "workspace_written": True,
        "tmp_written": True,
    }
    if any(probe.get(key) != value for key, value in expected.items()):
        raise ValueError("The unix_local Bubblewrap probe observed an unsafe sandbox layout.")
    external_connect = probe.get("external_connect")
    if not isinstance(external_connect, int) or external_connect == 0:
        raise ValueError("The unix_local Bubblewrap probe retained external network access.")
    if probe.get("vsock_socket_errno") != errno.EAFNOSUPPORT:
        raise ValueError("The unix_local Bubblewrap probe could create an AF_VSOCK socket.")


def validate_bwrap_confinement(workspace_parent: Path) -> None:
    """Fail closed unless the fixed Bubblewrap boundary passes an executable probe."""
    platform_name: str = sys.platform
    if platform_name != "linux":
        raise ValueError("The unix_local runtime requires Linux Bubblewrap confinement.")
    _validate_bwrap_host_paths()
    parent_namespaces = _namespace_inodes()
    probe_root = Path(tempfile.mkdtemp(prefix="sandbox-local-probe-", dir=workspace_parent))
    try:
        seccomp_fd = _create_sealed_seccomp_fd()
        try:
            command = build_bwrap_command(
                workspace_root=probe_root,
                command_parts=[
                    "/usr/bin/python3.12",
                    "-I",
                    "-S",
                    "-c",
                    _PROBE_SCRIPT,
                    str(probe_root),
                ],
                seccomp_fd=seccomp_fd,
            )
            try:
                result = subprocess.run(  # noqa: S603  # nosec B603
                    command,
                    cwd=probe_root,
                    env=dict(_FIXED_ENV),
                    capture_output=True,
                    check=False,
                    timeout=_PROBE_TIMEOUT_SECONDS,
                    pass_fds=(seccomp_fd,),
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise ValueError(f"The unix_local Bubblewrap probe could not run: {exc}") from exc
        finally:
            os.close(seccomp_fd)
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="replace").strip()
            raise ValueError(
                f"The unix_local Bubblewrap probe failed with exit {result.returncode}: {stderr}",
            )
        try:
            payload = json.loads(result.stdout)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("The unix_local Bubblewrap probe returned invalid JSON.") from exc
        _validate_probe_payload(payload, parent_namespaces=parent_namespaces)
    finally:
        shutil.rmtree(probe_root, ignore_errors=False)


def _restore_owned_workspace_permissions(workspace: Path) -> None:
    """Make only owned directories removable after confined processes stop."""
    parent = workspace.parent
    try:
        parent_stat = parent.lstat()
        workspace_stat = workspace.lstat()
    except FileNotFoundError:
        return
    expected_parent = Path(tempfile.gettempdir()).resolve(strict=True)
    if (
        not workspace.is_absolute()
        or parent.resolve(strict=True) != parent
        or parent != expected_parent
        or stat.S_ISLNK(parent_stat.st_mode)
        or not stat.S_ISDIR(parent_stat.st_mode)
        or parent_stat.st_uid != os.getuid()
        or parent_stat.st_gid != os.getgid()
        or stat.S_IMODE(parent_stat.st_mode) != 0o700
        or _OWNED_WORKSPACE_NAME.fullmatch(workspace.name) is None
        or stat.S_ISLNK(workspace_stat.st_mode)
        or not stat.S_ISDIR(workspace_stat.st_mode)
        or workspace_stat.st_uid != os.getuid()
        or workspace_stat.st_gid != os.getgid()
    ):
        raise RuntimeError("Refusing to repair an unsafe unix_local cleanup path.")
    if not shutil.rmtree.avoids_symlink_attacks:
        raise RuntimeError("Safe unix_local recursive cleanup is unavailable.")

    workspace.chmod(0o700, follow_symlinks=False)
    for current, directories, _files in os.walk(workspace, topdown=True, followlinks=False):
        for name in directories:
            candidate = Path(current, name)
            candidate_stat = candidate.lstat()
            if stat.S_ISLNK(candidate_stat.st_mode):
                continue
            if (
                not stat.S_ISDIR(candidate_stat.st_mode)
                or candidate_stat.st_uid != os.getuid()
                or candidate_stat.st_gid != os.getgid()
            ):
                raise RuntimeError("Refusing to repair an unowned unix_local directory.")
            candidate.chmod(0o700, follow_symlinks=False)


class BwrapUnixLocalSandboxSession(UnixLocalSandboxSession):
    """Pinned SDK local session whose every child command runs behind Bubblewrap."""

    def __init__(self, *, state: UnixLocalSandboxSessionState) -> None:
        super().__init__(state=state)
        self._spawn_tasks: set[asyncio.Task[asyncio.subprocess.Process]] = set()
        self._active_processes: set[asyncio.subprocess.Process] = set()
        self._closing: bool = False

    @classmethod
    def from_state(cls, state: UnixLocalSandboxSessionState) -> BwrapUnixLocalSandboxSession:
        return cls(state=state)

    def _validated_workspace_root(self) -> Path:
        workspace = Path(self.state.manifest.root)
        try:
            workspace_stat = workspace.lstat()
            resolved = workspace.resolve(strict=True)
        except OSError as exc:
            raise WorkspaceRootNotFoundError(path=workspace, cause=exc) from exc
        if (
            not workspace.is_absolute()
            or stat.S_ISLNK(workspace_stat.st_mode)
            or not stat.S_ISDIR(workspace_stat.st_mode)
            or resolved != workspace
            or workspace_stat.st_uid != os.getuid()
            or workspace_stat.st_gid != os.getgid()
            or stat.S_IMODE(workspace_stat.st_mode) != 0o700
        ):
            raise ExecTransportError(
                command=("<validate-workspace-root>",),
                context={"reason": "unsafe_unix_local_workspace_root"},
            )
        return workspace

    async def _prepare_backend_workspace(self) -> None:
        # The pinned client already creates its owned root. Never recreate an
        # absent or replaced path on the host during session start.
        self._validated_workspace_root()

    async def _resolved_exec_context(self) -> tuple[dict[str, str], str]:
        requested = self.state.manifest.environment.value
        if requested != _ALLOWED_MANIFEST_ENV:
            raise ExecTransportError(
                command=("<resolve-environment>",),
                context={"reason": "unix_local_manifest_environment_rejected"},
            )
        resolved = await self.state.manifest.environment.resolve()
        if resolved != _ALLOWED_MANIFEST_ENV:
            raise ExecTransportError(
                command=("<resolve-environment>",),
                context={"reason": "unix_local_manifest_environment_mismatch"},
            )
        workspace = self._validated_workspace_root()
        return dict(_FIXED_ENV), str(workspace)

    def _prepare_exec_command(
        self,
        *command: str | Path,
        shell: bool | list[str],
        user: str | User | None,
    ) -> list[str]:
        if user is not None:
            raise ExecTransportError(
                command=command,
                context={"reason": "unix_local_user_switch_rejected"},
            )
        # The SDK flag constructs argv; it is not subprocess ``shell=True``.
        return super()._prepare_exec_command(
            *command,
            shell=shell,  # nosec B604
            user=None,
        )

    def _session_closing(self) -> bool:
        return self._closing

    def _ensure_session_open(self, command: Sequence[str | Path]) -> None:
        if self._session_closing():
            raise ExecTransportError(
                command=command,
                context={"reason": "unix_local_session_is_closing"},
            )

    async def _spawn_tracked(
        self,
        *command: str,
        **kwargs: Any,
    ) -> asyncio.subprocess.Process:
        if self._session_closing():
            raise ExecTransportError(
                command=command,
                context={"reason": "unix_local_session_is_closing"},
            )
        spawn_task = asyncio.create_task(
            asyncio.create_subprocess_exec(
                *command,
                **kwargs,
            ),
        )
        self._spawn_tasks.add(spawn_task)

        def _capture_spawn_result(task: asyncio.Task[asyncio.subprocess.Process]) -> None:
            self._spawn_tasks.discard(task)
            if task.cancelled() or task.exception() is not None:
                return
            self._active_processes.add(task.result())

        spawn_task.add_done_callback(_capture_spawn_result)
        try:
            process = await asyncio.shield(spawn_task)
        except asyncio.CancelledError:
            process = await asyncio.shield(spawn_task)
            self._active_processes.add(process)
            await asyncio.shield(self._terminate_tracked_process(process))
            raise
        self._active_processes.add(process)
        if self._session_closing():
            await self._terminate_tracked_process(process)
            raise ExecTransportError(
                command=command,
                context={"reason": "unix_local_session_is_closing"},
            )
        return process

    async def _terminate_tracked_process(self, process: asyncio.subprocess.Process) -> None:
        if process.returncode is None:
            with suppress(OSError):
                os.killpg(process.pid, signal.SIGKILL)
        try:
            await asyncio.wait_for(
                asyncio.shield(process.wait()),
                timeout=_PROCESS_TEARDOWN_TIMEOUT_SECONDS,
            )
        except TimeoutError as exc:
            raise RuntimeError("A confined unix_local process could not be reaped.") from exc
        finally:
            if process.returncode is not None:
                self._active_processes.discard(process)

    async def _before_shutdown(self) -> None:
        # Close admission before taking the PTY registry snapshot. A concurrent
        # starter must either already be in that snapshot or reject under the
        # same registry lock below.
        self._closing = True
        await super()._before_shutdown()

    async def _shutdown_backend(self) -> None:
        self._closing = True
        pending_spawns = tuple(self._spawn_tasks)
        if pending_spawns:
            spawned = await asyncio.gather(*pending_spawns, return_exceptions=True)
            self._active_processes.update(
                process for process in spawned if isinstance(process, asyncio.subprocess.Process)
            )
        for process in tuple(self._active_processes):
            await self._terminate_tracked_process(process)
        if self._spawn_tasks or self._active_processes:
            raise RuntimeError("The unix_local process boundary did not become quiescent.")

    async def _watch_process_exit(self, entry: _UnixPtyProcessEntry) -> None:
        try:
            await super()._watch_process_exit(entry)
        finally:
            if entry.process.returncode is not None:
                self._active_processes.discard(entry.process)

    async def _terminate_pty_entry(self, entry: _UnixPtyProcessEntry) -> None:
        await super()._terminate_pty_entry(entry)
        await self._terminate_tracked_process(entry.process)

    async def _exec_internal(
        self,
        *command: str | Path,
        timeout: float | None = None,
    ) -> ExecResult:
        env, cwd = await self._resolved_exec_context()
        workspace_root = Path(cwd).resolve()
        command_parts = self._workspace_relative_command_parts(command, workspace_root)
        process_cwd, command_parts = self._shell_workspace_process_context(
            command_parts=command_parts,
            workspace_root=workspace_root,
            cwd=cwd,
        )
        seccomp_fd = _create_sealed_seccomp_fd()
        try:
            exec_command = self._confined_exec_command(
                command_parts=command_parts,
                workspace_root=workspace_root,
                env=env,
                seccomp_fd=seccomp_fd,
            )
            process = await self._spawn_tracked(
                *exec_command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=process_cwd,
                env=env,
                start_new_session=True,
                pass_fds=(seccomp_fd,),
            )
        finally:
            os.close(seccomp_fd)
        try:
            try:
                stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
            except TimeoutError as exc:
                await asyncio.shield(self._terminate_tracked_process(process))
                raise ExecTimeoutError(command=command, timeout_s=timeout, cause=exc) from exc
        except ExecTimeoutError:
            raise
        except asyncio.CancelledError:
            await asyncio.shield(self._terminate_tracked_process(process))
            raise
        except Exception as exc:
            await asyncio.shield(self._terminate_tracked_process(process))
            raise ExecTransportError(command=command, cause=exc) from exc
        finally:
            if process.returncode is not None:
                self._active_processes.discard(process)
        return ExecResult(
            stdout=stdout or b"",
            stderr=stderr or b"",
            exit_code=process.returncode or 0,
        )

    async def _spawn_pty_entry(
        self,
        *,
        exec_command: list[str],
        process_cwd: str,
        env: dict[str, str],
        seccomp_fd: int,
        tty: bool,
    ) -> _UnixPtyProcessEntry:
        if not tty:
            process = await self._spawn_tracked(
                *exec_command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=process_cwd,
                env=env,
                start_new_session=True,
                pass_fds=(seccomp_fd,),
            )
            entry = _UnixPtyProcessEntry(process=process, tty=False)
            entry.pump_tasks = [
                asyncio.create_task(self._pump_process_stream(entry, process.stdout)),
                asyncio.create_task(self._pump_process_stream(entry, process.stderr)),
            ]
            return entry

        primary_fd, secondary_fd = os.openpty()

        def _preexec() -> None:
            os.setsid()
            fcntl.ioctl(secondary_fd, termios.TIOCSCTTY, 0)
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            signal.signal(signal.SIGQUIT, signal.SIG_DFL)

        try:
            process = await self._spawn_tracked(
                *exec_command,
                stdin=secondary_fd,
                stdout=secondary_fd,
                stderr=secondary_fd,
                cwd=process_cwd,
                env=env,
                preexec_fn=_preexec,
                pass_fds=(seccomp_fd,),
            )
        except BaseException:
            with suppress(OSError):
                os.close(primary_fd)
            with suppress(OSError):
                os.close(secondary_fd)
            raise
        else:
            with suppress(OSError):
                os.close(secondary_fd)
        entry = _UnixPtyProcessEntry(process=process, tty=True, primary_fd=primary_fd)
        entry.pump_tasks = [asyncio.create_task(self._pump_pty_primary_fd(entry))]
        return entry

    async def pty_exec_start(
        self,
        *command: str | Path,
        timeout: float | None = None,
        shell: bool | list[str] = True,
        user: str | User | None = None,
        tty: bool = False,
        yield_time_s: float | None = None,
        max_output_tokens: int | None = None,
    ) -> PtyExecUpdate:
        _ = timeout
        env, cwd = await self._resolved_exec_context()
        workspace_root = Path(cwd).resolve()
        sanitized_command = self._prepare_exec_command(  # nosec B604
            *command,
            shell=shell,
            user=user,
        )
        command_parts = self._workspace_relative_command_parts(
            sanitized_command,
            workspace_root,
        )
        process_cwd, command_parts = self._shell_workspace_process_context(
            command_parts=command_parts,
            workspace_root=workspace_root,
            cwd=cwd,
        )
        seccomp_fd = _create_sealed_seccomp_fd()
        try:
            exec_command = self._confined_exec_command(
                command_parts=command_parts,
                workspace_root=workspace_root,
                env=env,
                seccomp_fd=seccomp_fd,
            )
            entry = await self._spawn_pty_entry(
                exec_command=exec_command,
                process_cwd=process_cwd,
                env=env,
                seccomp_fd=seccomp_fd,
                tty=tty,
            )
            process = entry.process
        except Exception as exc:
            raise ExecTransportError(command=command, cause=exc) from exc
        finally:
            os.close(seccomp_fd)
        entry.wait_task = asyncio.create_task(self._watch_process_exit(entry))
        process_id: int | None = None
        try:
            pruned_entry: _UnixPtyProcessEntry | None = None
            async with self._pty_lock:
                self._ensure_session_open(command)
                process_id = allocate_pty_process_id(self._reserved_pty_process_ids)
                self._reserved_pty_process_ids.add(process_id)
                pruned_entry = self._prune_pty_processes_if_needed()
                self._pty_processes[process_id] = entry
                process_count = len(self._pty_processes)
            if pruned_entry is not None:
                await self._terminate_pty_entry(pruned_entry)
            if process_count >= PTY_PROCESSES_WARNING:
                logger.warning(
                    "PTY process count reached warning threshold: %s active sessions",
                    process_count,
                )

            yield_time_ms = 10_000 if yield_time_s is None else int(yield_time_s * 1000)
            output, original_token_count = await self._collect_pty_output(
                entry=entry,
                yield_time_ms=clamp_pty_yield_time_ms(yield_time_ms),
                max_output_tokens=max_output_tokens,
            )
            return await self._finalize_pty_update(
                process_id=process_id,
                entry=entry,
                output=output,
                original_token_count=original_token_count,
            )
        except BaseException:
            if process_id is not None:
                async with self._pty_lock:
                    if self._pty_processes.get(process_id) is entry:
                        self._pty_processes.pop(process_id, None)
                        self._reserved_pty_process_ids.discard(process_id)
            await asyncio.shield(self._terminate_pty_entry(entry))
            await asyncio.shield(self._terminate_tracked_process(process))
            raise

    def _host_path(self, path: Path | str, *, for_write: bool = False) -> Path:
        _ = for_write
        workspace = self._validated_workspace_root()
        candidate = Path(path)
        if candidate.is_absolute():
            try:
                relative = candidate.relative_to(_VIRTUAL_WORKSPACE_ROOT)
            except ValueError:
                try:
                    relative = candidate.relative_to(workspace)
                except ValueError as exc:
                    raise InvalidManifestPathError(
                        rel=candidate,
                        reason="escape_root",
                        cause=exc,
                    ) from exc
        else:
            relative = candidate
        normalized = Path(os.path.normpath(workspace / relative))
        try:
            normalized.relative_to(workspace)
        except ValueError as exc:
            raise InvalidManifestPathError(
                rel=path,
                reason="escape_root",
                cause=exc,
            ) from exc
        return normalized

    def normalize_path(self, path: Path | str, *, for_write: bool = False) -> Path:
        """Return only the in-sandbox path; never disclose the host workspace path."""
        host_path = self._host_path(path, for_write=for_write)
        relative = host_path.relative_to(Path(self.state.manifest.root))
        return _VIRTUAL_WORKSPACE_ROOT / relative

    def _virtual_path(self, path: Path | str, *, for_write: bool = False) -> Path:
        host_path = self._host_path(path, for_write=for_write)
        relative = host_path.relative_to(Path(self.state.manifest.root))
        return _VIRTUAL_WORKSPACE_ROOT / relative

    async def ls(
        self,
        path: Path | str,
        *,
        user: str | User | None = None,
    ) -> list[FileEntry]:
        return await BaseSandboxSession.ls(self, path, user=user)

    async def mkdir(
        self,
        path: Path | str,
        *,
        parents: bool = False,
        user: str | User | None = None,
    ) -> None:
        await BaseSandboxSession.mkdir(self, path, parents=parents, user=user)

    async def rm(
        self,
        path: Path | str,
        *,
        recursive: bool = False,
        user: str | User | None = None,
    ) -> None:
        await BaseSandboxSession.rm(self, path, recursive=recursive, user=user)

    async def read(self, path: Path, *, user: str | User | None = None) -> io.IOBase:
        virtual_path = self._virtual_path(path)
        result = await self.exec("cat", "--", virtual_path, shell=False, user=user)
        if not result.ok():
            raise WorkspaceReadNotFoundError(
                path=virtual_path,
                context={
                    "stderr": result.stderr.decode("utf-8", errors="replace"),
                    "exit_code": result.exit_code,
                },
            )
        return io.BytesIO(result.stdout)

    async def write(
        self,
        path: Path,
        data: io.IOBase,
        *,
        user: str | User | None = None,
    ) -> None:
        if user is not None:
            raise ExecTransportError(
                command=("<write>",),
                context={"reason": "unix_local_user_switch_rejected"},
            )
        virtual_path = self._virtual_path(path, for_write=True)
        payload = coerce_write_payload(path=virtual_path, data=data)
        await self._write_stream_confined(virtual_path, payload.stream)

    async def _write_stream_confined(self, path: Path, stream: io.IOBase) -> None:
        env, cwd = await self._resolved_exec_context()
        workspace_root = Path(cwd).resolve()
        command_parts = [
            "sh",
            "-c",
            'mkdir -p "$(dirname "$1")" && cat > "$1"',
            "sh",
            str(path),
        ]
        process_cwd, command_parts = self._shell_workspace_process_context(
            command_parts=command_parts,
            workspace_root=workspace_root,
            cwd=cwd,
        )
        data = stream.read()
        if isinstance(data, str):
            data = data.encode("utf-8")
        elif not isinstance(data, bytes):
            data = bytes(data)
        seccomp_fd = _create_sealed_seccomp_fd()
        try:
            exec_command = self._confined_exec_command(
                command_parts=command_parts,
                workspace_root=workspace_root,
                env=env,
                seccomp_fd=seccomp_fd,
            )
            process = await self._spawn_tracked(
                *exec_command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=process_cwd,
                env=env,
                start_new_session=True,
                pass_fds=(seccomp_fd,),
            )
        finally:
            os.close(seccomp_fd)
        try:
            stdout, stderr = await process.communicate(data)
        except asyncio.CancelledError:
            await asyncio.shield(self._terminate_tracked_process(process))
            raise
        except Exception as exc:
            await asyncio.shield(self._terminate_tracked_process(process))
            raise WorkspaceArchiveWriteError(path=path, cause=exc) from exc
        finally:
            if process.returncode is not None:
                self._active_processes.discard(process)
        if process.returncode:
            raise WorkspaceArchiveWriteError(
                path=path,
                context={
                    "stdout": stdout.decode("utf-8", errors="replace"),
                    "stderr": stderr.decode("utf-8", errors="replace"),
                    "exit_code": process.returncode,
                },
            )

    async def persist_workspace(self) -> io.IOBase:
        raise WorkspaceArchiveReadError(
            path=_VIRTUAL_WORKSPACE_ROOT,
            context={"reason": "unix_local_archive_operations_disabled"},
            retryable=False,
        )

    async def hydrate_workspace(self, data: io.IOBase) -> None:
        _ = data
        raise WorkspaceArchiveWriteError(
            path=_VIRTUAL_WORKSPACE_ROOT,
            context={"reason": "unix_local_archive_operations_disabled"},
            retryable=False,
        )

    async def extract(
        self,
        path: Path | str,
        data: io.IOBase,
        *,
        compression_scheme: Literal["tar", "zip"] | None = None,
        archive_limits: SandboxArchiveLimits | None = None,
    ) -> None:
        _ = data, compression_scheme, archive_limits
        raise WorkspaceArchiveWriteError(
            path=self._virtual_path(path, for_write=True),
            context={"reason": "unix_local_archive_operations_disabled"},
            retryable=False,
        )

    async def _extract_tar_archive(
        self,
        *,
        archive_path: Path,
        destination_root: Path,
        data: io.IOBase,
        archive_limits: SandboxArchiveLimits | None = None,
    ) -> None:
        _ = archive_path, data, archive_limits
        raise WorkspaceArchiveWriteError(
            path=self._virtual_path(destination_root, for_write=True),
            context={"reason": "unix_local_archive_operations_disabled"},
            retryable=False,
        )

    async def _extract_zip_archive(
        self,
        *,
        archive_path: Path,
        destination_root: Path,
        data: io.IOBase,
        archive_limits: SandboxArchiveLimits | None = None,
    ) -> None:
        _ = archive_path, data, archive_limits
        raise WorkspaceArchiveWriteError(
            path=self._virtual_path(destination_root, for_write=True),
            context={"reason": "unix_local_archive_operations_disabled"},
            retryable=False,
        )

    @staticmethod
    def _shell_workspace_process_context(
        *,
        command_parts: list[str],
        workspace_root: Path,
        cwd: str,
    ) -> tuple[str, list[str]]:
        _ = cwd
        rewritten = [*command_parts]
        if len(rewritten) >= 3 and rewritten[0] == "sh" and rewritten[1] in {"-c", "-lc"}:
            shell_command = rewritten[2].replace(
                str(workspace_root),
                str(_VIRTUAL_WORKSPACE_ROOT),
            )
            rewritten[2] = f"cd {_VIRTUAL_WORKSPACE_ROOT} && {shell_command}"
        return str(workspace_root), rewritten

    def _confined_exec_command(
        self,
        *,
        command_parts: list[str],
        workspace_root: Path,
        env: Mapping[str, str],
        seccomp_fd: int | None = None,
    ) -> list[str]:
        if dict(env) != _FIXED_ENV:
            raise ExecTransportError(
                command=command_parts,
                context={"reason": "unix_local_environment_not_sanitized"},
            )
        if seccomp_fd is None:
            raise ExecTransportError(
                command=command_parts,
                context={"reason": "unix_local_seccomp_policy_missing"},
            )
        return build_bwrap_command(
            workspace_root=workspace_root,
            command_parts=command_parts,
            seccomp_fd=seccomp_fd,
        )


class BwrapSandboxSession(SandboxSession):
    """Instrumented public wrapper that keeps archive helpers fail closed."""

    @property
    def state(self) -> SandboxSessionState:
        inner_state = cast("UnixLocalSandboxSessionState", self._inner.state)
        public_manifest = inner_state.manifest.model_copy(
            update={"root": str(_VIRTUAL_WORKSPACE_ROOT)},
            deep=True,
        )
        return inner_state.model_copy(update={"manifest": public_manifest})

    @state.setter
    def state(self, value: SandboxSessionState) -> None:
        inner_state = cast("UnixLocalSandboxSessionState", self._inner.state)
        if not isinstance(value, UnixLocalSandboxSessionState):
            raise TypeError("The public unix_local state must remain a UnixLocal state.")
        if value.manifest.root != str(_VIRTUAL_WORKSPACE_ROOT):
            raise ValueError("The public unix_local manifest root must remain /workspace.")
        host_manifest = value.manifest.model_copy(
            update={"root": inner_state.manifest.root},
            deep=True,
        )
        self._inner.state = value.model_copy(update={"manifest": host_manifest})

    async def extract(
        self,
        path: Path | str,
        data: io.IOBase,
        *,
        compression_scheme: Literal["tar", "zip"] | None = None,
        archive_limits: SandboxArchiveLimits | None = None,
    ) -> None:
        _ = data, compression_scheme, archive_limits
        raise WorkspaceArchiveWriteError(
            path=self.normalize_path(path, for_write=True),
            context={"reason": "unix_local_archive_operations_disabled"},
            retryable=False,
        )

    async def _extract_tar_archive(
        self,
        *,
        archive_path: Path,
        destination_root: Path,
        data: io.IOBase,
        archive_limits: SandboxArchiveLimits | None = None,
    ) -> None:
        _ = archive_path, data, archive_limits
        raise WorkspaceArchiveWriteError(
            path=self.normalize_path(destination_root, for_write=True),
            context={"reason": "unix_local_archive_operations_disabled"},
            retryable=False,
        )

    async def _extract_zip_archive(
        self,
        *,
        archive_path: Path,
        destination_root: Path,
        data: io.IOBase,
        archive_limits: SandboxArchiveLimits | None = None,
    ) -> None:
        _ = archive_path, data, archive_limits
        raise WorkspaceArchiveWriteError(
            path=self.normalize_path(destination_root, for_write=True),
            context={"reason": "unix_local_archive_operations_disabled"},
            retryable=False,
        )


class BwrapUnixLocalSandboxClient(UnixLocalSandboxClient):
    """Use the pinned SDK client lifecycle while replacing its unsafe Linux session."""

    def _wrap_session(
        self,
        inner: BaseSandboxSession,
        *,
        instrumentation: Instrumentation | None = None,
    ) -> SandboxSession:
        if type(inner) is not UnixLocalSandboxSession:
            raise TypeError("BwrapUnixLocalSandboxClient requires the pinned UnixLocal session.")
        inner = BwrapUnixLocalSandboxSession.from_state(inner.state)
        return BwrapSandboxSession(
            inner,
            instrumentation=instrumentation,
            dependencies=self._resolve_dependencies(),
        )

    @staticmethod
    def _bwrap_inner(session: SandboxSession) -> BwrapUnixLocalSandboxSession:
        inner = session._inner  # pyright: ignore[reportPrivateUsage] - pinned SDK contract.
        if not isinstance(inner, BwrapUnixLocalSandboxSession):
            raise TypeError("BwrapUnixLocalSandboxClient requires its wrapped session.")
        return inner

    def host_workspace_root(self, session: SandboxSession) -> Path:
        """Return the custody-only host root without exposing it through SDK prompt state."""
        return Path(self._bwrap_inner(session).state.manifest.root)

    def clear_source_path_grants(self, session: SandboxSession) -> None:
        """Drop source grants from the trusted inner manifest after initial materialization."""
        inner = self._bwrap_inner(session)
        inner.state.manifest = inner.state.manifest.model_copy(
            update={"extra_path_grants": ()},
            deep=True,
        )

    async def delete(self, session: SandboxSession) -> SandboxSession:
        inner = self._bwrap_inner(session)
        workspace = Path(inner.state.manifest.root)
        workspace_root_owned = inner.state.workspace_root_owned
        try:
            await session.shutdown()
        except Exception as exc:
            raise RuntimeError(
                "Refusing to delete a unix_local workspace while confined processes may remain",
            ) from exc
        if workspace_root_owned:
            _restore_owned_workspace_permissions(workspace)
        deleted = await super().delete(session)
        if workspace_root_owned:
            try:
                workspace.lstat()
            except FileNotFoundError:
                pass
            else:
                raise RuntimeError("The unix_local temporary workspace could not be removed.")
        return deleted


def fixed_child_environment() -> Mapping[str, str]:
    """Expose the immutable child environment for focused contract tests."""
    return dict(_FIXED_ENV)


def bwrap_contract_paths() -> Mapping[str, Any]:
    """Expose fixed trusted paths for focused contract tests and attestation adapters."""
    return {
        "bwrap": _BWRAP_PATH,
        "toolchain": _TOOLCHAIN_ROOT,
        "runtime": _RUNTIME_ROOT,
        "system_files": _SYSTEM_FILES,
        "hidden_host_identity_files": _HIDDEN_HOST_IDENTITY_FILES,
    }
