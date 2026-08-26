"""Source-only policy and lifecycle for the built-in unix_local backend."""

from __future__ import annotations

import asyncio
import errno
import io
import json
import os
import socket
import stat
import struct
import subprocess
import sys
import tempfile
from contextlib import suppress
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from agents.run_context import RunContextWrapper
from agents.sandbox.capabilities.tools.view_image import ViewImageArgs, ViewImageTool
from agents.sandbox.errors import (
    ExecTransportError,
    InvalidManifestPathError,
    SandboxError,
    WorkspaceArchiveReadError,
    WorkspaceArchiveWriteError,
)
from agents.sandbox.manifest import Environment, Manifest
from agents.sandbox.runtime_agent_preparation import clone_capabilities, prepare_sandbox_agent
from agents.sandbox.workspace_paths import SandboxPathGrant
from agents.tool import FunctionTool

from strix.agents import factory, prompt
from strix.config import load_settings
from strix.core.inputs import build_root_task, build_scope_context
from strix.runtime import backends, session_manager, unix_local_bwrap


main_module = import_module("strix.interface.main")


if TYPE_CHECKING:
    from collections.abc import Iterator


def _local_target(path: Path) -> dict[str, Any]:
    return {
        "type": "local_code",
        "details": {"target_path": str(path), "workspace_subdir": "repo"},
        "original": str(path),
    }


def _local_source(path: Path) -> dict[str, Any]:
    return {
        "source_path": str(path),
        "workspace_subdir": "repo",
        "protect_metadata": True,
    }


def _extra_tool(name: str) -> FunctionTool:
    async def invoke(_ctx: Any, _input: str) -> str:
        return "unexpected"

    return FunctionTool(
        name=name,
        description="network-capable extension",
        params_json_schema={"type": "object", "properties": {}},
        on_invoke_tool=invoke,
    )


@pytest.fixture(autouse=True)
def _clear_session_cache() -> Iterator[None]:
    session_manager._SESSION_CACHE.clear()
    yield
    session_manager._SESSION_CACHE.clear()


def test_unix_local_is_registered_without_bind_mounts() -> None:
    assert backends.supported_backends() == ["docker", "unix_local"]
    assert backends.get_backend("unix_local") is backends._unix_local_backend
    assert backends.backend_supports_bind_mounts("unix_local") is False


def test_unix_local_startup_skips_all_docker_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        main_module,
        "load_settings",
        lambda: SimpleNamespace(runtime=SimpleNamespace(backend="unix_local")),
    )
    monkeypatch.setattr(main_module, "check_docker_installed", lambda: calls.append("cli"))
    monkeypatch.setattr(main_module, "pull_docker_image", lambda: calls.append("image"))
    monkeypatch.setattr(
        main_module,
        "validate_backend_environment",
        lambda name: calls.append(f"validate:{name}"),
    )

    main_module._prepare_runtime_backend()

    assert calls == ["validate:unix_local"]


async def test_unix_local_cleanup_failure_propagates() -> None:
    class FailingClient:
        async def delete(self, _session: object) -> None:
            raise RuntimeError("sentinel source-copy cleanup failure")

    session_manager._SESSION_CACHE["cleanup-failure"] = {
        "client": FailingClient(),
        "session": object(),
        "caido_client": None,
        "runtime_backend": "unix_local",
    }

    with pytest.raises(RuntimeError, match="source-copy cleanup failure"):
        await session_manager.cleanup("cleanup-failure")
    assert "cleanup-failure" not in session_manager._SESSION_CACHE


async def test_docker_cleanup_failure_remains_best_effort() -> None:
    class FailingClient:
        async def delete(self, _session: object) -> None:
            raise RuntimeError("sentinel docker cleanup failure")

    session_manager._SESSION_CACHE["docker-cleanup-failure"] = {
        "client": FailingClient(),
        "session": object(),
        "caido_client": None,
        "runtime_backend": "docker",
    }

    await session_manager.cleanup("docker-cleanup-failure")
    assert "docker-cleanup-failure" not in session_manager._SESSION_CACHE


def test_docker_startup_keeps_existing_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        main_module,
        "load_settings",
        lambda: SimpleNamespace(runtime=SimpleNamespace(backend="docker")),
    )
    monkeypatch.setattr(main_module, "check_docker_installed", lambda: calls.append("cli"))
    monkeypatch.setattr(main_module, "pull_docker_image", lambda: calls.append("image"))
    monkeypatch.setattr(
        main_module,
        "validate_backend_environment",
        lambda name: calls.append(f"validate:{name}"),
    )

    main_module._prepare_runtime_backend()

    assert calls == ["validate:docker", "cli", "image"]


def test_unix_local_prompt_and_tools_are_static_only(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load_settings()
    unix_settings = SimpleNamespace(
        runtime=SimpleNamespace(backend="unix_local"),
        context=settings.context,
    )
    monkeypatch.setattr(prompt, "load_settings", lambda: unix_settings)
    monkeypatch.setattr(factory, "load_settings", lambda: unix_settings)
    monkeypatch.setattr(factory, "_EXTRA_TOOLS", [_extra_tool("stale_mcp_tool")])

    agent = factory.build_strix_agent(
        is_root=True,
        is_whitebox=True,
        extra_tools=[_extra_tool("per_scan_network_tool")],
    )
    tool_names = {tool.name for tool in agent.tools}

    assert "SOURCE-ONLY OFFLINE RUNTIME" in agent.instructions
    assert "Do not install, download, or update anything" in agent.instructions
    assert "Caido CLI - Modern web proxy" not in agent.instructions
    assert "Proxy Automation From Python" not in agent.instructions
    assert "<available_skills>" not in agent.instructions
    assert "<specialized_knowledge>" not in agent.instructions
    assert "tooling/agent_browser" not in prompt._resolve_skills(
        requested=None,
        runtime_backend="unix_local",
    )
    assert {
        "load_skill",
        "web_search",
        "list_requests",
        "view_request",
        "repeat_request",
        "list_sitemap",
        "view_sitemap_entry",
        "scope_rules",
        "stale_mcp_tool",
        "per_scan_network_tool",
    }.isdisjoint(tool_names)


@pytest.mark.parametrize(
    ("mode", "uid", "gid"),
    [
        (stat.S_IFREG | 0o711, 0, 0),
        (stat.S_IFDIR | 0o711, 1, 0),
        (stat.S_IFDIR | 0o711, 0, 1),
        (stat.S_IFDIR | 0o755, 0, 0),
    ],
)
def test_unix_local_rejects_untrusted_runs_root(
    mode: int,
    uid: int,
    gid: int,
) -> None:
    path_stat = SimpleNamespace(st_mode=mode, st_uid=uid, st_gid=gid)

    with pytest.raises(ValueError, match="root-owned, root-grouped, and mode 0711"):
        backends._validate_unix_local_runs_root(path_stat)  # type: ignore[arg-type]


def test_unix_local_rejects_symlinked_runs_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_runs = tmp_path / "real-runs"
    workspace = real_runs / "session" / "work" / "sandboxes"
    workspace.mkdir(parents=True)
    alias = tmp_path / "runs"
    alias.symlink_to(real_runs, target_is_directory=True)
    monkeypatch.setattr(backends, "_BROKER_RUNS_ROOT", alias)
    monkeypatch.setattr(backends, "_validate_unix_local_runs_ancestor_chain", lambda: None)

    with pytest.raises(ValueError, match="canonical and not symlinks"):
        backends._validate_unix_local_broker_ancestors(alias / "session" / "work" / "sandboxes")


def test_unix_local_rejects_writable_runs_root_ancestor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writable_ancestor = Path("/var/lib")

    def fake_lstat(path: Path) -> SimpleNamespace:
        mode = 0o775 if path == writable_ancestor else 0o755
        return SimpleNamespace(st_mode=stat.S_IFDIR | mode, st_uid=0, st_gid=0)

    def fake_resolve(path: Path, *, strict: bool = False) -> Path:
        _ = strict
        return path

    monkeypatch.setattr(Path, "lstat", fake_lstat)
    monkeypatch.setattr(Path, "resolve", fake_resolve)

    with pytest.raises(ValueError, match="runs-root ancestors"):
        backends._validate_unix_local_runs_ancestor_chain()


def test_unix_local_prompt_uses_temp_copy_path(tmp_path: Path) -> None:
    source = tmp_path / "source"
    config = {
        "_runtime_backend": "unix_local",
        "_runtime_workspace_root": "/workspace",
        "targets": [_local_target(source)],
    }

    task = build_root_task(config)
    scope = build_scope_context(config)

    assert "available at: /workspace/repo" in task
    assert "isolated writable copy" in task
    assert "mounted live" not in task
    assert scope["authorized_targets"][0]["workspace_path"] == "/workspace/repo"


async def _lock_workspace_from_agent(session: Any, workspace: Path) -> None:
    result = await session.exec(
        "sh",
        "-c",
        "mkdir /workspace/locked && chmod 000 /workspace/locked && chmod 000 /workspace",
        shell=False,
    )
    assert result.exit_code == 0
    assert stat.S_IMODE(workspace.stat().st_mode) == 0


async def _assert_non_shell_c_preserved(session: Any) -> None:
    exec_result = await session.exec(
        sys.executable,
        "-c",
        "print('exec-c-preserved')",
        shell=False,
    )
    pty_result = await session.pty_exec_start(
        sys.executable,
        "-c",
        "print('pty-c-preserved')",
        shell=False,
        tty=False,
        yield_time_s=1,
    )
    assert exec_result.stdout == b"exec-c-preserved\n"
    assert pty_result.output == b"pty-c-preserved\n"


async def test_source_is_copied_to_owned_temp_workspace_and_cleaned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    original = b"exact source bytes\x00\xff"
    (source / "nested").mkdir()
    (source / "nested" / "payload.bin").write_bytes(original)

    monkeypatch.setenv("STRIX_DOCKER_SANDBOX_NETWORK", "none")
    workspace_parent = tmp_path / "workspace-parent"
    workspace_parent.mkdir(mode=0o700)
    monkeypatch.setenv("TMPDIR", str(workspace_parent))
    monkeypatch.setenv("STRIX_UNIX_LOCAL_WORKSPACE_PARENT", str(workspace_parent))
    monkeypatch.setattr(tempfile, "tempdir", str(workspace_parent))

    def validated_workspace_parent() -> Path:
        return workspace_parent.resolve()

    monkeypatch.setattr(
        backends,
        "_unix_local_workspace_parent",
        validated_workspace_parent,
    )
    monkeypatch.setattr(backends, "_validate_unix_local_confinement", lambda _parent: None)
    monkeypatch.setattr(
        session_manager,
        "load_settings",
        lambda: SimpleNamespace(runtime=SimpleNamespace(backend="unix_local")),
    )

    def bypass_bwrap(
        _self: unix_local_bwrap.BwrapUnixLocalSandboxSession,
        *,
        command_parts: list[str],
        workspace_root: Path,
        env: dict[str, str],
        seccomp_fd: int | None = None,
    ) -> list[str]:
        _ = env, seccomp_fd
        return [part.replace("/workspace", str(workspace_root)) for part in command_parts]

    monkeypatch.setattr(
        unix_local_bwrap.BwrapUnixLocalSandboxSession,
        "_confined_exec_command",
        bypass_bwrap,
    )
    monkeypatch.setattr(
        unix_local_bwrap,
        "_create_sealed_seccomp_fd",
        lambda: os.open(os.devnull, os.O_RDONLY),
    )

    async def caido_must_not_start(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("unix_local must never bootstrap Caido")

    monkeypatch.setattr(session_manager, "bootstrap_caido", caido_must_not_start)
    phases: list[str] = []
    workspace: Path | None = None
    try:
        bundle = await session_manager.create_or_reuse(
            "unix-copy",
            image="ignored-for-unix-local",
            local_sources=[_local_source(source)],
            targets=[_local_target(source)],
            status_sink=phases.append,
        )
        session = bundle["session"]
        client = bundle["client"]
        assert isinstance(client, unix_local_bwrap.BwrapUnixLocalSandboxClient)
        workspace = client.host_workspace_root(session)
        copied = workspace / "repo" / "nested" / "payload.bin"

        assert session.state.manifest.root == "/workspace"
        assert session.state.workspace_root_owned is True
        assert session.state.exposed_ports == ()
        assert bundle["caido_client"] is None
        assert phases == ["Starting sandbox workspace"]
        assert workspace != source
        assert copied.read_bytes() == original
        assert session.state.manifest.extra_path_grants == ()

        await _assert_non_shell_c_preserved(session)

        copied.write_bytes(b"workspace mutation")
        assert (source / "nested" / "payload.bin").read_bytes() == original

        await _lock_workspace_from_agent(session, workspace)
    finally:
        await session_manager.cleanup("unix-copy")

    assert workspace is not None
    assert not workspace.exists()


async def test_pty_start_racing_shutdown_is_rejected_and_reaped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_parent = tmp_path / "workspace-parent"
    workspace_parent.mkdir(mode=0o700)
    monkeypatch.setattr(tempfile, "tempdir", str(workspace_parent))

    def bypass_bwrap(
        _self: unix_local_bwrap.BwrapUnixLocalSandboxSession,
        *,
        command_parts: list[str],
        workspace_root: Path,
        env: dict[str, str],
        seccomp_fd: int | None = None,
    ) -> list[str]:
        _ = env, seccomp_fd
        return [part.replace("/workspace", str(workspace_root)) for part in command_parts]

    monkeypatch.setattr(
        unix_local_bwrap.BwrapUnixLocalSandboxSession,
        "_confined_exec_command",
        bypass_bwrap,
    )
    monkeypatch.setattr(
        unix_local_bwrap,
        "_create_sealed_seccomp_fd",
        lambda: os.open(os.devnull, os.O_RDONLY),
    )

    client = unix_local_bwrap.BwrapUnixLocalSandboxClient()
    session = await client.create(
        manifest=Manifest(
            environment=Environment(value={"PYTHONUNBUFFERED": "1"}),
        ),
        options=None,
    )
    workspace = client.host_workspace_root(session)
    inner = client._bwrap_inner(session)
    entry_spawned = asyncio.Event()
    release_entry = asyncio.Event()
    spawned_entries: list[Any] = []
    original_spawn = inner._spawn_pty_entry

    async def pause_after_spawn(**kwargs: Any) -> Any:
        entry = await original_spawn(**kwargs)
        spawned_entries.append(entry)
        entry_spawned.set()
        await release_entry.wait()
        return entry

    monkeypatch.setattr(inner, "_spawn_pty_entry", pause_after_spawn)
    try:
        await session.start()
        pty_start = asyncio.create_task(
            session.pty_exec_start(
                sys.executable,
                "-c",
                "import time; time.sleep(60)",
                shell=False,
                tty=True,
                yield_time_s=0.01,
            ),
        )
        await asyncio.wait_for(entry_spawned.wait(), timeout=2)
        shutdown = asyncio.create_task(session.shutdown())
        while not inner._closing:
            await asyncio.sleep(0)
        release_entry.set()

        with pytest.raises(ExecTransportError):
            await pty_start
        await shutdown

        assert spawned_entries[0].primary_fd is None
        assert not inner._spawn_tasks
        assert not inner._active_processes
        assert not inner._pty_processes
        assert not inner._reserved_pty_process_ids
    finally:
        release_entry.set()
        await client.delete(session)

    assert not workspace.exists()


def test_bwrap_command_has_fixed_boundary_and_environment(tmp_path: Path) -> None:
    workspace = tmp_path / "sandbox-local-contract"
    sandbox_tmp = "/tmp"  # noqa: S108 - asserted fresh in-namespace tmpfs.
    sandbox_home = "/tmp/home"  # noqa: S108 - asserted private in-namespace home.
    command = unix_local_bwrap.build_bwrap_command(
        workspace_root=workspace,
        command_parts=["python3", "-V"],
        seccomp_fd=9,
    )
    paths = unix_local_bwrap.bwrap_contract_paths()

    assert command[0] == "/opt/purple-loop/toolchain/bin/bwrap"
    assert paths["bwrap"] == Path(command[0])
    assert paths["toolchain"] == Path("/opt/purple-loop/toolchain")
    assert {
        "--unshare-user",
        "--unshare-pid",
        "--unshare-net",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-cgroup",
        "--disable-userns",
        "--assert-userns-disabled",
        "--clearenv",
        "--proc",
        "--dev",
        "--tmpfs",
    }.issubset(command)
    assert "--share-net" not in command
    assert command[-3:] == ["--", "python3", "-V"]
    bind_index = command.index("--bind")
    assert command[bind_index + 1 : bind_index + 3] == [str(workspace), "/workspace"]
    assert command.count(str(workspace)) == 1
    remount_index = command.index("--remount-ro")
    assert command[remount_index : remount_index + 2] == ["--remount-ro", "/"]
    assert command.count("--remount-ro") == 1
    assert bind_index < remount_index < command.index("--chdir")

    clearenv_index = command.index("--clearenv")
    assert command[: clearenv_index + 1] == [
        "/opt/purple-loop/toolchain/bin/bwrap",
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
    ]
    observed_env_items: list[tuple[str, str]] = []
    assert command[clearenv_index + 1 : clearenv_index + 3] == ["--seccomp", "9"]
    index = clearenv_index + 3
    while command[index] == "--setenv":
        observed_env_items.append((command[index + 1], command[index + 2]))
        index += 3
    observed_env = dict(observed_env_items)
    assert observed_env_items == [
        ("HOME", sandbox_home),
        ("PATH", "/opt/purple-loop/toolchain/bin:/usr/bin:/bin"),
        ("TMPDIR", sandbox_tmp),
        ("LANG", "C.UTF-8"),
        ("LC_ALL", "C.UTF-8"),
        ("TERM", "dumb"),
        ("TZ", "UTC"),
        ("PWD", "/workspace"),
        ("PYTHONUNBUFFERED", "1"),
        ("SEMGREP_SEND_METRICS", "off"),
        ("SEMGREP_ENABLE_VERSION_CHECK", "0"),
        ("TRIVY_OFFLINE_SCAN", "true"),
        ("TRIVY_SKIP_DB_UPDATE", "true"),
    ]
    assert observed_env == dict(unix_local_bwrap.fixed_child_environment())
    assert "LLM_API_KEY" not in observed_env
    assert "TARGET_API_TOKEN" not in observed_env
    assert command[index:] == [
        "--hostname",
        "strix-source-only",
        "--ro-bind",
        "/usr",
        "/usr",
        "--dir",
        "/opt",
        "--dir",
        "/opt/purple-loop",
        "--ro-bind",
        "/opt/purple-loop/toolchain",
        "/opt/purple-loop/toolchain",
        "--dir",
        "/etc",
        "--dir",
        "/etc/ssl",
        "--dir",
        "/etc/ssl/certs",
        "--ro-bind",
        "/etc/ld.so.cache",
        "/etc/ld.so.cache",
        "--ro-bind",
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/ssl/certs/ca-certificates.crt",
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
        sandbox_tmp,
        "--chmod",
        "1777",
        sandbox_tmp,
        "--dir",
        sandbox_home,
        "--chmod",
        "0700",
        sandbox_home,
        "--bind",
        str(workspace),
        "/workspace",
        "--remount-ro",
        "/",
        "--chdir",
        "/workspace",
        "--",
        "python3",
        "-V",
    ]
    assert paths["system_files"] == (
        Path("/etc/ld.so.cache"),
        Path("/etc/ssl/certs/ca-certificates.crt"),
    )
    assert paths["hidden_host_identity_files"] == (
        "/etc/passwd",
        "/etc/group",
        "/etc/nsswitch.conf",
    )


def _evaluate_seccomp_filter(*, architecture: int, syscall: int, argument0: int) -> int:
    policy = unix_local_bwrap._seccomp_filter_bytes()
    instructions = [
        struct.unpack_from("=HBBI", policy, offset)
        for offset in range(0, len(policy), struct.calcsize("=HBBI"))
    ]
    values = {
        unix_local_bwrap._SECCOMP_DATA_ARCH_OFFSET: architecture,
        unix_local_bwrap._SECCOMP_DATA_NR_OFFSET: syscall,
        unix_local_bwrap._SECCOMP_DATA_ARG0_OFFSET: argument0,
    }
    accumulator = 0
    instruction = 0
    while instruction < len(instructions):
        code, true_offset, false_offset, value = instructions[instruction]
        if code == unix_local_bwrap._BPF_LD_W_ABS:
            accumulator = values[value]
            instruction += 1
        elif code in {
            unix_local_bwrap._BPF_JMP_JEQ_K,
            unix_local_bwrap._BPF_JMP_JGE_K,
        }:
            matched = (
                accumulator == value
                if code == unix_local_bwrap._BPF_JMP_JEQ_K
                else accumulator >= value
            )
            instruction += 1 + (true_offset if matched else false_offset)
        elif code == unix_local_bwrap._BPF_RET_K:
            return value
        else:  # pragma: no cover - test helper rejects a changed policy encoding.
            raise AssertionError(f"unexpected classic BPF opcode: {code}")
    raise AssertionError("seccomp filter did not return a decision")


@pytest.mark.parametrize(
    ("architecture", "socket_syscall", "socketpair_syscall"),
    [
        (
            unix_local_bwrap._AUDIT_ARCH_X86_64,
            unix_local_bwrap._X86_64_SOCKET,
            unix_local_bwrap._X86_64_SOCKETPAIR,
        ),
        (
            unix_local_bwrap._AUDIT_ARCH_AARCH64,
            unix_local_bwrap._AARCH64_SOCKET,
            unix_local_bwrap._AARCH64_SOCKETPAIR,
        ),
    ],
)
def test_seccomp_filter_allows_local_families_and_denies_network_escape_abis(
    architecture: int,
    socket_syscall: int,
    socketpair_syscall: int,
) -> None:
    allow = unix_local_bwrap._SECCOMP_RET_ALLOW
    unsupported = unix_local_bwrap._SECCOMP_RET_ERRNO | errno.EAFNOSUPPORT
    denied = unix_local_bwrap._SECCOMP_RET_ERRNO | errno.EPERM

    for family in unix_local_bwrap._ALLOWED_SOCKET_FAMILIES:
        assert (
            _evaluate_seccomp_filter(
                architecture=architecture,
                syscall=socket_syscall,
                argument0=family,
            )
            == allow
        )
    assert (
        _evaluate_seccomp_filter(
            architecture=architecture,
            syscall=socket_syscall,
            argument0=getattr(socket, "AF_VSOCK", 40),
        )
        == unsupported
    )
    assert (
        _evaluate_seccomp_filter(
            architecture=architecture,
            syscall=socketpair_syscall,
            argument0=getattr(socket, "AF_VSOCK", 40),
        )
        == unsupported
    )
    assert (
        _evaluate_seccomp_filter(
            architecture=architecture,
            syscall=unix_local_bwrap._IO_URING_SETUP,
            argument0=0,
        )
        == denied
    )


def test_seccomp_filter_denies_x32_and_unknown_architectures() -> None:
    assert (
        _evaluate_seccomp_filter(
            architecture=unix_local_bwrap._AUDIT_ARCH_X86_64,
            syscall=unix_local_bwrap._X32_SYSCALL_BIT | unix_local_bwrap._X86_64_SOCKET,
            argument0=socket.AF_UNIX,
        )
        == unix_local_bwrap._SECCOMP_RET_ERRNO | errno.EPERM
    )
    assert (
        _evaluate_seccomp_filter(
            architecture=0,
            syscall=unix_local_bwrap._X86_64_SOCKET,
            argument0=socket.AF_UNIX,
        )
        == unix_local_bwrap._SECCOMP_RET_KILL_PROCESS
    )


async def test_bwrap_session_drops_ambient_and_rejects_manifest_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sentinel-llm")
    monkeypatch.setenv("TARGET_API_TOKEN", "sentinel-target")
    client = unix_local_bwrap.BwrapUnixLocalSandboxClient()
    session = await client.create(
        manifest=Manifest(
            root=str(tmp_path),
            environment=Environment(value={"PYTHONUNBUFFERED": "1"}),
        ),
        options=None,
    )
    inner = session._inner

    assert isinstance(inner, unix_local_bwrap.BwrapUnixLocalSandboxSession)
    env, cwd = await inner._resolved_exec_context()
    assert env == dict(unix_local_bwrap.fixed_child_environment())
    assert cwd == str(tmp_path)
    assert "LLM_API_KEY" not in env
    assert "TARGET_API_TOKEN" not in env

    rejected = await client.create(
        manifest=Manifest(
            root=str(tmp_path),
            environment=Environment(
                value={"PYTHONUNBUFFERED": "1", "TARGET_API_TOKEN": "sentinel"},
            ),
        ),
        options=None,
    )
    with pytest.raises(ExecTransportError, match="exec transport error"):
        await rejected._inner._resolved_exec_context()


async def test_bwrap_session_exposes_only_virtual_paths_and_disables_archives(
    tmp_path: Path,
) -> None:
    client = unix_local_bwrap.BwrapUnixLocalSandboxClient()
    session = await client.create(
        manifest=Manifest(
            root=str(tmp_path),
            environment=Environment(value={"PYTHONUNBUFFERED": "1"}),
        ),
        options=None,
    )
    inner = session._inner

    assert isinstance(session, unix_local_bwrap.BwrapSandboxSession)
    assert session.state.manifest.root == "/workspace"
    assert client.host_workspace_root(session) == tmp_path
    assert inner.normalize_path("repo/file.py") == Path("/workspace/repo/file.py")
    assert inner.normalize_path(tmp_path / "repo" / "file.py") == Path(
        "/workspace/repo/file.py",
    )
    with pytest.raises(InvalidManifestPathError):
        inner.normalize_path("/proc/1/environ")
    with pytest.raises(InvalidManifestPathError):
        inner.normalize_path("../../outside")
    with pytest.raises(WorkspaceArchiveReadError):
        await session.persist_workspace()
    with pytest.raises(WorkspaceArchiveWriteError):
        await session.hydrate_workspace(io.BytesIO(b"archive"))
    with pytest.raises(WorkspaceArchiveWriteError):
        await session.extract(Path("payload.tar"), io.BytesIO(b"archive"))


async def test_sdk_composed_instructions_never_disclose_host_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = load_settings()
    unix_settings = SimpleNamespace(
        runtime=SimpleNamespace(backend="unix_local"),
        context=settings.context,
    )
    monkeypatch.setattr(factory, "load_settings", lambda: unix_settings)
    client = unix_local_bwrap.BwrapUnixLocalSandboxClient()
    session = await client.create(
        manifest=Manifest(
            root=str(tmp_path),
            environment=Environment(value={"PYTHONUNBUFFERED": "1"}),
        ),
        options=None,
    )
    agent = factory.build_strix_agent(is_root=True, is_whitebox=True)
    capabilities = clone_capabilities(agent.capabilities)
    for capability in capabilities:
        capability.bind(session)
    prepared = prepare_sandbox_agent(
        agent=agent,
        session=session,
        capabilities=capabilities,
    )
    assert callable(prepared.instructions)
    instructions = await prepared.instructions(RunContextWrapper(context=None), prepared)

    assert instructions is not None
    assert "/workspace" in instructions
    assert str(tmp_path) not in instructions


async def test_public_view_image_accepts_only_advertised_virtual_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = unix_local_bwrap.BwrapUnixLocalSandboxClient()
    session = await client.create(
        manifest=Manifest(
            root=str(tmp_path),
            environment=Environment(value={"PYTHONUNBUFFERED": "1"}),
        ),
        options=None,
    )
    observed: list[Path] = []

    async def read_image(path: Path, **_kwargs: Any) -> io.BytesIO:
        observed.append(path)
        return io.BytesIO(b"\x89PNG\r\n\x1a\nminimal")

    monkeypatch.setattr(session, "read", read_image)
    result = await ViewImageTool(session=session).run(
        ViewImageArgs(path="/workspace/image.png"),
    )

    assert observed == [Path("/workspace/image.png")]
    assert not isinstance(result, str)
    assert result.image_url.startswith("data:image/png;base64,")
    host_path = client.host_workspace_root(session) / "image.png"
    with pytest.raises(InvalidManifestPathError):
        await ViewImageTool(session=session).run(ViewImageArgs(path=str(host_path)))


def test_bwrap_rejects_a_writable_runtime_ancestor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_ancestor = Path("/opt/purple-loop")

    def fake_lstat(path: Path) -> SimpleNamespace:
        mode = 0o775 if path == bad_ancestor else 0o755
        return SimpleNamespace(st_mode=stat.S_IFDIR | mode, st_uid=0, st_gid=0)

    def fake_resolve(path: Path, *, strict: bool = False) -> Path:
        _ = strict
        return path

    monkeypatch.setattr(Path, "lstat", fake_lstat)
    monkeypatch.setattr(Path, "resolve", fake_resolve)

    with pytest.raises(ValueError, match="runtime ancestors"):
        unix_local_bwrap._validate_trusted_ancestor_chain(
            Path("/opt/purple-loop/toolchain/bin"),
        )


def test_bwrap_rejects_a_hard_linked_system_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    system_file = Path("/etc/ssl/certs/ca-certificates.crt")
    path_stat = SimpleNamespace(
        st_mode=stat.S_IFREG | 0o644,
        st_uid=0,
        st_gid=0,
        st_nlink=2,
    )

    def fake_resolve(path: Path, *, strict: bool = False) -> Path:
        _ = strict
        return path

    monkeypatch.setattr(unix_local_bwrap, "_validate_trusted_ancestor_chain", lambda _path: None)
    monkeypatch.setattr(Path, "lstat", lambda _path: path_stat)
    monkeypatch.setattr(Path, "resolve", fake_resolve)

    with pytest.raises(ValueError, match="canonical, root-owned"):
        unix_local_bwrap._trusted_root_owned_path(system_file, regular_file=True)


def _safe_probe_payload(parent_namespaces: dict[str, int]) -> dict[str, Any]:
    return {
        "env": dict(unix_local_bwrap.fixed_child_environment()),
        "namespaces": {name: inode + 1 for name, inode in parent_namespaces.items()},
        "interfaces": ["lo"],
        "default_route": False,
        "external_connect": 101,
        "vsock_socket_errno": errno.EAFNOSUPPORT,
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


def test_bwrap_probe_uses_sanitized_env_and_cleans_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent_namespaces = {
        name: index for index, name in enumerate(unix_local_bwrap._NAMESPACE_NAMES, start=10)
    }
    captured: dict[str, Any] = {}

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        captured["command"] = command
        captured.update(kwargs)
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=json.dumps(_safe_probe_payload(parent_namespaces)).encode(),
            stderr=b"",
        )

    monkeypatch.setattr(unix_local_bwrap.sys, "platform", "linux")
    monkeypatch.setattr(unix_local_bwrap, "_validate_bwrap_host_paths", lambda: None)
    monkeypatch.setattr(
        unix_local_bwrap,
        "_create_sealed_seccomp_fd",
        lambda: os.open(os.devnull, os.O_RDONLY),
    )
    monkeypatch.setattr(unix_local_bwrap, "_namespace_inodes", lambda: parent_namespaces)
    monkeypatch.setattr(unix_local_bwrap.subprocess, "run", fake_run)

    unix_local_bwrap.validate_bwrap_confinement(tmp_path)

    assert captured["env"] == dict(unix_local_bwrap.fixed_child_environment())
    assert not list(tmp_path.glob("sandbox-local-probe-*"))


def test_bwrap_probe_fails_closed_on_reused_namespace() -> None:
    parent_namespaces = {
        name: index for index, name in enumerate(unix_local_bwrap._NAMESPACE_NAMES, start=10)
    }
    payload = _safe_probe_payload(parent_namespaces)
    payload["namespaces"]["net"] = parent_namespaces["net"]

    with pytest.raises(ValueError, match="fresh namespaces"):
        unix_local_bwrap._validate_probe_payload(
            payload,
            parent_namespaces=parent_namespaces,
        )


@pytest.mark.parametrize(
    ("field", "unsafe_value"),
    [
        ("ca_bundle_readable_nonempty", False),
        ("synthetic_root_read_only", False),
        ("synthetic_root_write_errno", 0),
        ("workspace_written", False),
        ("tmp_written", False),
    ],
)
def test_bwrap_probe_requires_read_only_root_and_writable_data_mounts(
    field: str,
    unsafe_value: object,
) -> None:
    parent_namespaces = {
        name: index for index, name in enumerate(unix_local_bwrap._NAMESPACE_NAMES, start=10)
    }
    payload = _safe_probe_payload(parent_namespaces)
    payload[field] = unsafe_value

    with pytest.raises(ValueError, match="unsafe sandbox layout"):
        unix_local_bwrap._validate_probe_payload(
            payload,
            parent_namespaces=parent_namespaces,
        )


def test_bwrap_probe_process_failure_is_fatal_and_cleaned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent_namespaces = {
        name: index for index, name in enumerate(unix_local_bwrap._NAMESPACE_NAMES, start=10)
    }

    def failed_probe(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(
            command,
            1,
            stdout=b"",
            stderr=b"bwrap: creating new namespace failed",
        )

    monkeypatch.setattr(unix_local_bwrap.sys, "platform", "linux")
    monkeypatch.setattr(unix_local_bwrap, "_validate_bwrap_host_paths", lambda: None)
    monkeypatch.setattr(
        unix_local_bwrap,
        "_create_sealed_seccomp_fd",
        lambda: os.open(os.devnull, os.O_RDONLY),
    )
    monkeypatch.setattr(unix_local_bwrap, "_namespace_inodes", lambda: parent_namespaces)
    monkeypatch.setattr(unix_local_bwrap.subprocess, "run", failed_probe)

    with pytest.raises(ValueError, match="creating new namespace failed"):
        unix_local_bwrap.validate_bwrap_confinement(tmp_path)

    assert not list(tmp_path.glob("sandbox-local-probe-*"))


def test_bwrap_probe_rejects_available_vsock_socket() -> None:
    parent_namespaces = {
        name: index for index, name in enumerate(unix_local_bwrap._NAMESPACE_NAMES, start=10)
    }
    payload = _safe_probe_payload(parent_namespaces)
    payload["vsock_socket_errno"] = 0

    with pytest.raises(ValueError, match="AF_VSOCK"):
        unix_local_bwrap._validate_probe_payload(
            payload,
            parent_namespaces=parent_namespaces,
        )


def test_unix_local_admission_fails_when_bwrap_is_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STRIX_DOCKER_SANDBOX_NETWORK", "none")
    monkeypatch.setattr(backends, "_unix_local_workspace_parent", lambda: tmp_path)

    def unavailable(_parent: Path) -> None:
        raise ValueError("required Bubblewrap executable unavailable")

    monkeypatch.setattr(backends, "_validate_unix_local_confinement", unavailable)

    with pytest.raises(ValueError, match="Bubblewrap executable unavailable"):
        backends.validate_backend_environment("unix_local")


async def _assert_broker_stdin_closed(session: Any) -> None:
    broker_stdin_secret = b"sentinel-broker-stdin"
    saved_stdin = os.dup(0)
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, broker_stdin_secret)
        os.close(write_fd)
        write_fd = -1
        os.dup2(read_fd, 0)
        os.close(read_fd)
        read_fd = -1
        stdin_result = await session.exec(
            "python3",
            "-I",
            "-S",
            "-c",
            "import sys; data=sys.stdin.buffer.read(); print('EOF' if not data else data)",
            shell=False,
            timeout=3,
        )
        pty_stdin_result = await session.pty_exec_start(
            "python3",
            "-I",
            "-S",
            "-c",
            "import sys; data=sys.stdin.buffer.read(); print('EOF' if not data else data)",
            shell=False,
            tty=False,
            yield_time_s=1,
        )
    finally:
        os.dup2(saved_stdin, 0)
        os.close(saved_stdin)
        if read_fd >= 0:
            os.close(read_fd)
        if write_fd >= 0:
            os.close(write_fd)
    assert stdin_result.stdout == b"EOF\n"
    assert broker_stdin_secret not in stdin_result.stdout
    assert pty_stdin_result.output == b"EOF\n"
    assert broker_stdin_secret not in pty_stdin_result.output


async def _run_offline_tool_smoke(session: Any) -> None:
    commands = [
        ["git", "-C", "/workspace/repo", "status", "--short"],
        [
            "semgrep",
            "--config",
            "/workspace/repo/semgrep.yml",
            "--json",
            "/workspace/repo/app.py",
        ],
        [
            "gitleaks",
            "detect",
            "--no-git",
            "--source",
            "/workspace/repo",
            "--no-banner",
            "--exit-code",
            "0",
        ],
        [
            "trivy",
            "fs",
            "--offline-scan",
            "--skip-db-update",
            "--scanners",
            "secret",
            "--exit-code",
            "0",
            "/workspace/repo",
        ],
        [
            "sg",
            "--pattern",
            "eval($A)",
            "--lang",
            "python",
            "/workspace/repo/app.py",
        ],
    ]
    for command in commands:
        result = await session.exec(*command, shell=False, timeout=20)
        assert result.exit_code == 0, (command, result.stdout, result.stderr)


async def _assert_cancelled_process_cleanup(session: Any) -> None:
    await session.exec("mkfifo", "/workspace/read-fifo", shell=False)
    canceled_read = asyncio.create_task(session.read(Path("read-fifo")))
    await asyncio.sleep(0.05)
    canceled_read.cancel()
    with pytest.raises(asyncio.CancelledError):
        await canceled_read

    await session.exec("mkfifo", "/workspace/write-fifo", shell=False)
    canceled_write = asyncio.create_task(
        session.write(Path("write-fifo"), io.BytesIO(b"blocked")),
    )
    await asyncio.sleep(0.05)
    canceled_write.cancel()
    with pytest.raises(asyncio.CancelledError):
        await canceled_write

    live_pty = await session.pty_exec_start(
        "sh",
        "-c",
        "while :; do sleep 1; done",
        shell=False,
        tty=False,
        yield_time_s=0.05,
    )
    assert live_pty.process_id is not None


@pytest.mark.skipif(
    sys.platform != "linux" or not Path("/opt/purple-loop/toolchain/bin/bwrap").is_file(),
    reason="requires the provisioned Purple Loop Linux Bubblewrap toolchain",
)
async def test_provisioned_bwrap_blocks_secrets_files_and_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_parent = tmp_path / "sandboxes"
    workspace_parent.mkdir(mode=0o700)
    source = tmp_path / "source"
    source.mkdir()
    (source / "source.txt").write_text("copied source", encoding="utf-8")
    (source / "app.py").write_text("result = eval(user_input)\n", encoding="utf-8")
    (source / "semgrep.yml").write_text(
        """rules:
  - id: local-eval
    message: local eval
    severity: WARNING
    languages: [python]
    pattern: eval(...)
""",
        encoding="utf-8",
    )
    subprocess.run(  # noqa: S603 - fixed system executable, synthetic test source.
        ["/usr/bin/git", "init", "--quiet", str(source)],
        check=True,
        capture_output=True,
    )
    outside = tmp_path / "outside-token"
    outside.write_text("sentinel-target", encoding="utf-8")
    monkeypatch.setattr(tempfile, "tempdir", str(workspace_parent))
    monkeypatch.setenv("LLM_API_KEY", "sentinel-llm")
    monkeypatch.setenv("TARGET_API_TOKEN", "sentinel-target")

    unix_local_bwrap.validate_bwrap_confinement(workspace_parent)
    client = unix_local_bwrap.BwrapUnixLocalSandboxClient()
    session = await client.create(
        manifest=Manifest(
            entries={"repo": session_manager.LocalDir(src=source)},
            environment=Environment(value={"PYTHONUNBUFFERED": "1"}),
            extra_path_grants=(SandboxPathGrant(path=str(source), read_only=True),),
        ),
        options=None,
    )
    workspace = client.host_workspace_root(session)
    try:
        await session.start()
        env_result = await session.exec("env", shell=False)
        child_env = dict(
            line.split("=", 1) for line in env_result.stdout.decode().splitlines() if "=" in line
        )
        assert child_env == dict(unix_local_bwrap.fixed_child_environment())

        outside_result = await session.exec(
            "python3",
            "-I",
            "-S",
            "-c",
            "import os,sys; sys.exit(0 if not os.path.exists(sys.argv[1]) else 1)",
            str(outside),
            shell=False,
        )
        assert outside_result.exit_code == 0

        network_result = await session.exec(
            "python3",
            "-I",
            "-S",
            "-c",
            (
                "import socket,sys; s=socket.socket(); s.settimeout(.25); "
                "rc=s.connect_ex(('1.1.1.1',53)); s.close(); sys.exit(rc == 0)"
            ),
            shell=False,
        )
        assert network_result.exit_code == 0

        await _assert_broker_stdin_closed(session)

        tools_result = await session.exec(
            "sh",
            "-c",
            'test "$HOME" = /tmp/home; '
            'test "$(stat -c %a "$HOME")" = 700; '
            "test ! -e /etc/passwd; test ! -e /etc/group; "
            "test ! -e /etc/nsswitch.conf; "
            'test -z "$(getent passwd || true)"; '
            'test -z "$(getent group || true)"; '
            'printf home-ok > "$HOME/tool-home-write"; '
            'test -f "$HOME/tool-home-write"; '
            "printf writable > /workspace/writable.txt",
            shell=False,
        )
        assert tools_result.exit_code == 0
        await _run_offline_tool_smoke(session)
        assert (workspace / "writable.txt").read_text(encoding="utf-8") == "writable"
        assert (workspace / "repo" / "source.txt").read_text(encoding="utf-8") == "copied source"

        await _assert_cancelled_process_cleanup(session)
    finally:
        await client.delete(session)

    inner = client._bwrap_inner(session)
    assert not inner._spawn_tasks
    assert not inner._active_processes
    assert not inner._pty_processes
    remaining = subprocess.run(  # noqa: S603 - fixed system executable and owned test path.
        ["/usr/bin/pgrep", "-f", str(workspace)],
        check=False,
        capture_output=True,
    )
    assert remaining.returncode == 1, remaining.stdout
    assert not workspace.exists()


async def _exercise_raced_filesystem_apis(session: Any) -> None:
    for _ in range(25):
        try:
            handle = await session.read(Path("race-root/subdir/token"))
            try:
                assert b"sentinel-outside-token" not in handle.read()
            finally:
                handle.close()
        except SandboxError:
            pass

        with suppress(SandboxError):
            await session.write(
                Path("race-root/subdir/written"),
                io.BytesIO(b"confined-write"),
            )

        try:
            entries = await session.ls("race-root/subdir")
            assert "outside-only" not in "\n".join(str(entry.path) for entry in entries)
        except SandboxError:
            pass

        with suppress(SandboxError):
            await session.mkdir("race-root/subdir/created", parents=True)

        with suppress(SandboxError):
            await session.rm("race-root/subdir/remove-me")

        with suppress(SandboxError):
            await session.apply_patch(
                {
                    "type": "create_file",
                    "path": "race-root/subdir/patched.txt",
                    "diff": "+confined-patch\n",
                },
            )


@pytest.mark.skipif(
    sys.platform != "linux" or not Path("/opt/purple-loop/toolchain/bin/bwrap").is_file(),
    reason="requires the provisioned Purple Loop Linux Bubblewrap toolchain",
)
async def test_provisioned_bwrap_filesystem_operations_resist_symlink_race(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_parent = tmp_path / "sandboxes"
    workspace_parent.mkdir(mode=0o700)
    outside_root = tmp_path / "outside"
    outside_dir = outside_root / "subdir"
    outside_dir.mkdir(parents=True)
    outside_token = outside_dir / "token"
    outside_remove = outside_dir / "remove-me"
    outside_token.write_bytes(b"sentinel-outside-token")
    outside_remove.write_bytes(b"sentinel-must-remain")
    (outside_dir / "outside-only").write_bytes(b"must-not-list")
    monkeypatch.setattr(tempfile, "tempdir", str(workspace_parent))

    client = unix_local_bwrap.BwrapUnixLocalSandboxClient()
    session = await client.create(
        manifest=Manifest(
            environment=Environment(value={"PYTHONUNBUFFERED": "1"}),
        ),
        options=None,
    )
    workspace = client.host_workspace_root(session)
    try:
        await session.start()
        await session.mkdir("safe-root/subdir", parents=True)
        await session.write(Path("safe-root/subdir/token"), io.BytesIO(b"inside-only"))
        await session.write(Path("safe-root/subdir/remove-me"), io.BytesIO(b"inside-only"))
        race = await session.pty_exec_start(
            "sh",
            "-c",
            (
                "while :; do "
                "ln -sfn /workspace/safe-root /workspace/race-root; "
                'ln -sfn "$1" /workspace/race-root; '
                "done"
            ),
            "sh",
            str(outside_root),
            shell=False,
            tty=False,
            yield_time_s=0.05,
        )
        assert race.process_id is not None

        await _exercise_raced_filesystem_apis(session)

        with pytest.raises(WorkspaceArchiveReadError):
            await session.persist_workspace()
    finally:
        await client.delete(session)

    assert outside_token.read_bytes() == b"sentinel-outside-token"
    assert outside_remove.read_bytes() == b"sentinel-must-remain"
    assert not (outside_dir / "written").exists()
    assert not (outside_dir / "created").exists()
    assert not (outside_dir / "patched.txt").exists()
    assert not workspace.exists()


@pytest.mark.parametrize("profile", [None, "", "bridge", "default"])
async def test_unix_local_requires_explicit_network_none_profile(
    profile: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if profile is None:
        monkeypatch.delenv("STRIX_DOCKER_SANDBOX_NETWORK", raising=False)
    else:
        monkeypatch.setenv("STRIX_DOCKER_SANDBOX_NETWORK", profile)

    with pytest.raises(ValueError, match="network-none"):
        await backends._unix_local_backend(
            image="ignored",
            manifest=Manifest(),
            exposed_ports=(),
            bind_mounts=[],
        )


async def test_unix_local_requires_broker_workspace_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STRIX_DOCKER_SANDBOX_NETWORK", "none")
    monkeypatch.delenv("STRIX_UNIX_LOCAL_WORKSPACE_PARENT", raising=False)

    with pytest.raises(ValueError, match="STRIX_UNIX_LOCAL_WORKSPACE_PARENT"):
        await backends._unix_local_backend(
            image="ignored",
            manifest=Manifest(),
            exposed_ports=(),
            bind_mounts=[],
        )


def test_unix_local_rejects_tmpdir_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace_parent = tmp_path / "sandboxes"
    workspace_parent.mkdir(mode=0o700)
    alias = tmp_path / "alias"
    alias.symlink_to(workspace_parent, target_is_directory=True)
    monkeypatch.setenv("STRIX_UNIX_LOCAL_WORKSPACE_PARENT", str(workspace_parent))
    monkeypatch.setenv("TMPDIR", str(alias))
    monkeypatch.setattr(backends, "_validate_unix_local_parent_leaf", lambda _stat: None)
    monkeypatch.setattr(backends, "_validate_unix_local_broker_ancestors", lambda _path: None)

    with pytest.raises(ValueError, match="must name the same directory"):
        backends._unix_local_workspace_parent()


@pytest.mark.parametrize(
    ("exposed_ports", "bind_mounts", "message"),
    [
        ((48080,), [], "exposed ports or Caido"),
        ((), [{"source": "/host/source", "target": "/workspace/repo"}], "bind mounts"),
    ],
)
async def test_unix_local_rejects_ports_and_bind_mounts(
    exposed_ports: tuple[int, ...],
    bind_mounts: list[dict[str, Any]],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STRIX_DOCKER_SANDBOX_NETWORK", "none")

    with pytest.raises(ValueError, match=message):
        await backends._unix_local_backend(
            image="ignored",
            manifest=Manifest(),
            exposed_ports=exposed_ports,
            bind_mounts=bind_mounts,
        )


@pytest.mark.parametrize(
    "target_type",
    ["web_application", "repository", "api_spec", "ip_address", "unknown"],
)
def test_unix_local_rejects_networked_and_non_source_targets(target_type: str) -> None:
    with pytest.raises(ValueError, match="source-only"):
        backends.validate_backend_targets("unix_local", [{"type": target_type}])


async def test_unix_local_requires_source_material(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STRIX_DOCKER_SANDBOX_NETWORK", "none")
    monkeypatch.setattr(
        session_manager,
        "load_settings",
        lambda: SimpleNamespace(runtime=SimpleNamespace(backend="unix_local")),
    )

    with pytest.raises(ValueError, match="at least one local source"):
        await session_manager.create_or_reuse(
            "no-source",
            image="ignored",
            local_sources=[],
            targets=[],
        )
