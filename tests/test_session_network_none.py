"""Sandbox session behavior for Docker's network-isolated ``none`` mode."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from strix.runtime import session_manager


if TYPE_CHECKING:
    from collections.abc import Iterator


class _Session:
    def __init__(self) -> None:
        self.resolved_ports: list[int] = []

    async def resolve_exposed_port(self, port: int) -> Any:
        self.resolved_ports.append(port)
        return SimpleNamespace(host="127.0.0.1", port=port, tls=False)


class _CaidoClient:
    async def aclose(self) -> None:
        return None


@pytest.fixture(autouse=True)
def _clear_session_cache() -> Iterator[None]:
    session_manager._SESSION_CACHE.clear()
    yield
    session_manager._SESSION_CACHE.clear()


def _install_backend(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], _Session]:
    captured: dict[str, Any] = {}
    session = _Session()

    async def backend(**kwargs: Any) -> tuple[object, _Session]:
        captured.update(kwargs)
        return object(), session

    monkeypatch.setattr(
        session_manager,
        "load_settings",
        lambda: SimpleNamespace(runtime=SimpleNamespace(backend="docker")),
    )
    monkeypatch.setattr(session_manager, "get_backend", lambda _name: backend)
    monkeypatch.setattr(session_manager, "backend_supports_bind_mounts", lambda _name: True)
    return captured, session


async def test_network_none_disables_caido_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRIX_DOCKER_SANDBOX_NETWORK", "none")
    captured, session = _install_backend(monkeypatch)

    async def bootstrap_must_not_run(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Caido bootstrap must not run without sandbox networking")

    monkeypatch.setattr(session_manager, "bootstrap_caido", bootstrap_must_not_run)
    phases: list[str] = []

    bundle = await session_manager.create_or_reuse(
        "offline",
        image="strix-sandbox:test",
        local_sources=[],
        status_sink=phases.append,
    )

    environment = await captured["manifest"].environment.resolve()
    assert captured["exposed_ports"] == ()
    assert session.resolved_ports == []
    assert bundle["caido_client"] is None
    assert "Setting up the proxy" not in phases
    assert "HOST_GATEWAY" not in environment
    assert not {"http_proxy", "https_proxy", "ALL_PROXY", "NO_PROXY"} & environment.keys()


async def test_default_network_keeps_caido_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STRIX_DOCKER_SANDBOX_NETWORK", raising=False)
    captured, session = _install_backend(monkeypatch)
    bootstrap_calls: list[tuple[Any, str, str]] = []

    async def bootstrap(
        sandbox_session: Any,
        *,
        host_url: str,
        container_url: str,
    ) -> Any:
        bootstrap_calls.append((sandbox_session, host_url, container_url))
        return _CaidoClient()

    monkeypatch.setattr(session_manager, "bootstrap_caido", bootstrap)
    phases: list[str] = []

    bundle = await session_manager.create_or_reuse(
        "proxied",
        image="strix-sandbox:test",
        local_sources=[],
        status_sink=phases.append,
    )
    await bundle["caido_client"].get()

    environment = await captured["manifest"].environment.resolve()
    assert captured["exposed_ports"] == (session_manager._CONTAINER_CAIDO_PORT,)
    assert session.resolved_ports == [session_manager._CONTAINER_CAIDO_PORT]
    assert phases == ["Starting sandbox container", "Setting up the proxy"]
    assert environment["http_proxy"] == "http://127.0.0.1:48080"
    assert environment["https_proxy"] == "http://127.0.0.1:48080"
    assert environment["ALL_PROXY"] == "http://127.0.0.1:48080"
    assert environment["HOST_GATEWAY"] == "host.docker.internal"
    assert bootstrap_calls == [(session, "http://127.0.0.1:48080", "http://127.0.0.1:48080")]
    await bundle["caido_client"].aclose()
