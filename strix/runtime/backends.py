"""Sandbox backend registry — selected via STRIX_RUNTIME_BACKEND (default: docker)."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import stat
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from agents.sandbox.manifest import Manifest


logger = logging.getLogger(__name__)


SandboxBackend = Callable[..., Awaitable[tuple[Any, Any]]]

_UNIX_LOCAL_BACKEND = "unix_local"
_NETWORK_PROFILE_ENV = "STRIX_DOCKER_SANDBOX_NETWORK"
_UNIX_LOCAL_WORKSPACE_PARENT_ENV = "STRIX_UNIX_LOCAL_WORKSPACE_PARENT"
_UNIX_LOCAL_WORKSPACE_NAME = re.compile(r"sandbox-local-[A-Za-z0-9_-]+\Z")
_BROKER_RUNS_ROOT = Path("/var/lib/purple-loop/runs")


def _validate_unix_local_parent_leaf(path_stat: os.stat_result) -> None:
    if not stat.S_ISDIR(path_stat.st_mode):
        raise ValueError(f"{_UNIX_LOCAL_WORKSPACE_PARENT_ENV} must name a directory.")
    if os.getuid() == 0:
        raise ValueError("The unix_local runtime refuses to run Strix as root.")
    if path_stat.st_uid != os.getuid() or path_stat.st_gid != os.getgid():
        raise ValueError(
            f"{_UNIX_LOCAL_WORKSPACE_PARENT_ENV} must be owned by the Strix UID and GID.",
        )
    if stat.S_IMODE(path_stat.st_mode) != 0o700:
        raise ValueError(f"{_UNIX_LOCAL_WORKSPACE_PARENT_ENV} must have mode 0700.")


def _validate_unix_local_runs_root(path_stat: os.stat_result) -> None:
    if (
        not stat.S_ISDIR(path_stat.st_mode)
        or path_stat.st_uid != 0
        or path_stat.st_gid != 0
        or stat.S_IMODE(path_stat.st_mode) != 0o711
    ):
        raise ValueError(
            f"{_BROKER_RUNS_ROOT} must be root-owned, root-grouped, and mode 0711.",
        )


def _validate_unix_local_runs_ancestor_chain() -> None:
    for candidate in reversed((_BROKER_RUNS_ROOT, *_BROKER_RUNS_ROOT.parents)):
        try:
            candidate_stat = candidate.lstat()
            resolved = candidate.resolve(strict=True)
        except OSError as exc:
            raise ValueError(
                f"Invalid unix_local broker runs-root ancestor {candidate}: {exc}",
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
                "unix_local broker runs-root ancestors must be canonical, root-owned, "
                f"root-grouped, and non-writable: {candidate}",
            )


def _validate_unix_local_broker_ancestors(path: Path) -> None:
    _validate_unix_local_runs_ancestor_chain()
    work_dir = path.parent
    session_dir = work_dir.parent
    try:
        work_stat = work_dir.lstat()
        session_stat = session_dir.lstat()
        runs_stat = _BROKER_RUNS_ROOT.lstat()
    except OSError as exc:
        raise ValueError(f"Invalid unix_local broker workspace layout: {exc}") from exc
    trusted_dirs = (path, work_dir, session_dir, _BROKER_RUNS_ROOT)
    if any(candidate.resolve(strict=False) != candidate for candidate in trusted_dirs):
        raise ValueError("unix_local broker workspace paths must be canonical and not symlinks.")
    if path.name != "sandboxes" or work_dir.name != "work":
        raise ValueError("The unix_local workspace parent must be <session>/work/sandboxes.")
    try:
        session_rel = session_dir.relative_to(_BROKER_RUNS_ROOT)
    except ValueError as exc:
        raise ValueError(
            f"The unix_local session directory must be directly under {_BROKER_RUNS_ROOT}.",
        ) from exc
    if len(session_rel.parts) != 1:
        raise ValueError(
            f"The unix_local session directory must be directly under {_BROKER_RUNS_ROOT}.",
        )
    _validate_unix_local_runs_root(runs_stat)
    if (
        not stat.S_ISDIR(work_stat.st_mode)
        or work_stat.st_uid != os.getuid()
        or work_stat.st_gid != os.getgid()
        or stat.S_IMODE(work_stat.st_mode) != 0o700
    ):
        raise ValueError("The unix_local work directory must be runner-owned with mode 0700.")
    if (
        not stat.S_ISDIR(session_stat.st_mode)
        or session_stat.st_uid != 0
        or session_stat.st_gid != os.getgid()
        or stat.S_IMODE(session_stat.st_mode) != 0o710
    ):
        raise ValueError(
            "The unix_local session directory must be root-owned, runner-grouped, and mode 0710.",
        )


def _unix_local_workspace_parent() -> Path:
    """Return the broker-created temp parent after validating its trust shape."""
    raw = os.environ.get(_UNIX_LOCAL_WORKSPACE_PARENT_ENV, "").strip()
    if not raw:
        raise ValueError(
            f"The unix_local runtime requires {_UNIX_LOCAL_WORKSPACE_PARENT_ENV}.",
        )
    path = Path(raw)
    if not path.is_absolute():
        raise ValueError(f"{_UNIX_LOCAL_WORKSPACE_PARENT_ENV} must be an absolute path.")
    try:
        path_stat = path.lstat()
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"Invalid {_UNIX_LOCAL_WORKSPACE_PARENT_ENV}: {exc}") from exc
    if stat.S_ISLNK(path_stat.st_mode) or resolved != path:
        raise ValueError(f"{_UNIX_LOCAL_WORKSPACE_PARENT_ENV} must be canonical and not a symlink.")
    _validate_unix_local_parent_leaf(path_stat)
    _validate_unix_local_broker_ancestors(path)

    tmpdir = os.environ.get("TMPDIR", "").strip()
    if not tmpdir or Path(tmpdir) != path:
        raise ValueError(
            f"TMPDIR and {_UNIX_LOCAL_WORKSPACE_PARENT_ENV} must name the same directory.",
        )
    return path


def validate_backend_environment(name: str) -> Path | None:
    """Validate built-in backend admission state before any session reuse."""
    if name != _UNIX_LOCAL_BACKEND:
        return None
    if os.environ.get(_NETWORK_PROFILE_ENV, "").strip() != "none":
        raise ValueError(
            "The unix_local runtime requires the source-only network-none profile "
            f"({_NETWORK_PROFILE_ENV}=none).",
        )
    workspace_parent = _unix_local_workspace_parent()
    _validate_unix_local_confinement(workspace_parent)
    return workspace_parent


def _validate_unix_local_confinement(workspace_parent: Path) -> None:
    from strix.runtime.unix_local_bwrap import validate_bwrap_confinement

    validate_bwrap_confinement(workspace_parent)


def _validate_unix_local_workspace_root(root: str, parent: Path) -> None:
    """Prove the SDK-created disposable root is one direct child of ``parent``."""
    path = Path(root)
    try:
        path_stat = path.lstat()
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"Invalid SDK-created unix_local workspace: {exc}") from exc
    if (
        not path.is_absolute()
        or stat.S_ISLNK(path_stat.st_mode)
        or not stat.S_ISDIR(path_stat.st_mode)
        or resolved != path
        or path.parent != parent
        or _UNIX_LOCAL_WORKSPACE_NAME.fullmatch(path.name) is None
        or path_stat.st_uid != os.getuid()
        or path_stat.st_gid != os.getgid()
        or stat.S_IMODE(path_stat.st_mode) != 0o700
    ):
        raise ValueError("The SDK created an unsafe unix_local workspace root.")


async def _docker_backend(
    *,
    image: str,
    manifest: Manifest,
    exposed_ports: tuple[int, ...],
    bind_mounts: list[dict[str, Any]] | None = None,
) -> tuple[Any, Any]:
    """Bring up a session backed by the local Docker daemon.

    Uses :class:`StrixDockerSandboxClient` to inject NET_ADMIN /
    NET_RAW caps + ``host.docker.internal`` host-gateway. Imports
    ``docker`` lazily so deployments that target a non-Docker
    backend don't need the docker-py library installed.

    ``session.start()`` is what materializes the manifest into the running
    container — the SDK's ``client.create()`` only builds the inner session
    object without applying it. ``async with session:`` would call it too, but
    Strix manages session lifetime explicitly via ``client.delete()`` so we
    trigger ``start()`` ourselves.
    """
    import docker
    from agents.sandbox.sandboxes.docker import DockerSandboxClientOptions

    from strix.runtime.docker_client import StrixDockerSandboxClient

    client = StrixDockerSandboxClient(docker.from_env())
    client.strix_bind_mounts = bind_mounts or []
    options = DockerSandboxClientOptions(image=image, exposed_ports=exposed_ports)
    session = await client.create(options=options, manifest=manifest)
    await session.start()
    return client, session


async def _unix_local_backend(
    *,
    image: str,
    manifest: Manifest,
    exposed_ports: tuple[int, ...],
    bind_mounts: list[dict[str, Any]] | None = None,
) -> tuple[Any, Any]:
    """Bring up a source-only session in an SDK-owned temporary directory.

    The pinned ``UnixLocalSandboxClient`` owns source materialization and
    cleanup. Strix replaces its Linux command session with a mandatory,
    executable-probed Bubblewrap boundary so agent commands receive neither
    the orchestrator environment nor the host filesystem/network namespace.
    """
    _ = image
    if exposed_ports:
        raise ValueError("The unix_local runtime does not support exposed ports or Caido.")
    if bind_mounts:
        raise ValueError("The unix_local runtime does not support host bind mounts.")
    workspace_parent = validate_backend_environment(_UNIX_LOCAL_BACKEND)
    if workspace_parent is None:
        raise RuntimeError("The unix_local workspace parent was not validated.")

    from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClientOptions

    from strix.runtime.unix_local_bwrap import BwrapUnixLocalSandboxClient

    client = BwrapUnixLocalSandboxClient()
    session = await client.create(
        options=UnixLocalSandboxClientOptions(exposed_ports=()),
        manifest=manifest,
    )
    try:
        _validate_unix_local_workspace_root(
            str(client.host_workspace_root(session)),
            workspace_parent,
        )
        await session.start()
        # LocalDir needs read-only source grants while the SDK copies host
        # files. Do not retain those grants for commands the agent executes.
        client.clear_source_path_grants(session)
    except BaseException:
        with contextlib.suppress(Exception):
            await client.delete(session)
        raise
    return client, session


_BACKENDS: dict[str, SandboxBackend] = {
    "docker": _docker_backend,
    _UNIX_LOCAL_BACKEND: _unix_local_backend,
}

_BIND_MOUNT_BACKENDS: set[str] = {"docker"}


def get_backend(name: str) -> SandboxBackend:
    """Return the backend factory for ``name`` or raise.

    Args:
        name: Backend identifier (e.g. ``"docker"``). Match is exact;
            no fallback. Unknown values raise so config typos surface
            immediately instead of silently picking a default.
    """
    backend = _BACKENDS.get(name)
    if backend is None:
        supported = ", ".join(sorted(_BACKENDS))
        raise ValueError(
            f"Unknown STRIX_RUNTIME_BACKEND: {name!r} (supported: {supported})",
        )
    logger.debug("Selected sandbox backend: %s", name)
    return backend


def register_backend(
    name: str,
    backend: SandboxBackend,
    *,
    supports_bind_mounts: bool = False,
) -> None:
    """Register a custom backend under ``name``.

    Intended for downstream users who ship their own runtime — register
    before any ``session_manager.create_or_reuse`` call. Re-registering
    an existing name overwrites the prior entry. ``supports_bind_mounts``
    defaults to False: a remote runtime cannot see the caller's filesystem, so
    it is handed local sources as manifest entries to upload instead.
    """
    _BACKENDS[name] = backend
    if supports_bind_mounts:
        _BIND_MOUNT_BACKENDS.add(name)
    else:
        _BIND_MOUNT_BACKENDS.discard(name)
    logger.info("Registered sandbox backend: %s (bind mounts: %s)", name, supports_bind_mounts)


def backend_supports_bind_mounts(name: str) -> bool:
    return name in _BIND_MOUNT_BACKENDS


def supported_backends() -> list[str]:
    return sorted(_BACKENDS)


def validate_backend_targets(name: str, targets: list[dict[str, Any]]) -> None:
    """Reject target kinds that a built-in backend cannot safely support."""
    if name != _UNIX_LOCAL_BACKEND:
        return
    rejected = sorted(
        {
            str(target.get("type") or "unknown")
            for target in targets
            if target.get("type") != "local_code"
        }
    )
    if rejected:
        raise ValueError(
            "The unix_local runtime is source-only and accepts local directory "
            f"targets only; rejected target type(s): {', '.join(rejected)}.",
        )
