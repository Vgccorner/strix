"""Source-only policy and lifecycle for the built-in unix_local backend."""

from __future__ import annotations

import stat
import tempfile
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from agents.sandbox.manifest import Manifest
from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxSession
from agents.tool import FunctionTool

from strix.agents import factory, prompt
from strix.config import load_settings
from strix.core.inputs import build_root_task, build_scope_context
from strix.runtime import backends, session_manager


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

    with pytest.raises(ValueError, match="canonical and not symlinks"):
        backends._validate_unix_local_broker_ancestors(alias / "session" / "work" / "sandboxes")


def test_unix_local_prompt_uses_temp_copy_path(tmp_path: Path) -> None:
    source = tmp_path / "source"
    workspace = tmp_path / "sandbox-local-test"
    config = {
        "_runtime_backend": "unix_local",
        "_runtime_workspace_root": str(workspace),
        "targets": [_local_target(source)],
    }

    task = build_root_task(config)
    scope = build_scope_context(config)

    assert f"available at: {workspace}/repo" in task
    assert "isolated writable copy" in task
    assert "mounted live" not in task
    assert scope["authorized_targets"][0]["workspace_path"] == f"{workspace}/repo"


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
    monkeypatch.setattr(
        session_manager,
        "load_settings",
        lambda: SimpleNamespace(runtime=SimpleNamespace(backend="unix_local")),
    )

    def bypass_nested_macos_sandbox(
        _self: UnixLocalSandboxSession,
        *,
        command_parts: list[str],
        workspace_root: Path,
        env: dict[str, str],
    ) -> list[str]:
        _ = workspace_root, env
        return command_parts

    monkeypatch.setattr(
        UnixLocalSandboxSession,
        "_confined_exec_command",
        bypass_nested_macos_sandbox,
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
        workspace = Path(session.state.manifest.root)
        copied = workspace / "repo" / "nested" / "payload.bin"

        assert session.state.workspace_root_owned is True
        assert session.state.exposed_ports == ()
        assert bundle["caido_client"] is None
        assert phases == ["Starting sandbox workspace"]
        assert workspace != source
        assert copied.read_bytes() == original
        assert session.state.manifest.extra_path_grants == ()

        copied.write_bytes(b"workspace mutation")
        assert (source / "nested" / "payload.bin").read_bytes() == original
    finally:
        await session_manager.cleanup("unix-copy")

    assert workspace is not None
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
