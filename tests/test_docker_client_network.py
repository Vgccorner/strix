"""Docker create arguments for isolated and default sandbox networking."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock

from agents.sandbox.manifest import Manifest

from strix.runtime import docker_client as docker_client_module
from strix.runtime.docker_client import StrixDockerSandboxClient


if TYPE_CHECKING:
    import pytest


def _client() -> StrixDockerSandboxClient:
    client = StrixDockerSandboxClient.__new__(StrixDockerSandboxClient)
    client.docker_client = MagicMock()
    client.docker_client.containers.create.return_value = MagicMock(short_id="container-id")
    client.image_exists = MagicMock(return_value=True)
    client.strix_bind_mounts = None
    return client


async def test_network_none_removes_published_ports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRIX_DOCKER_SANDBOX_NETWORK", "none")
    client = _client()

    await client._create_container("strix-sandbox:test", exposed_ports=(48080,))

    create_kwargs = client.docker_client.containers.create.call_args.kwargs
    assert create_kwargs["network"] == "none"
    assert "ports" not in create_kwargs
    assert create_kwargs["entrypoint"] == ["tail"]
    assert create_kwargs["command"] == ["-f", "/dev/null"]
    assert "extra_hosts" not in create_kwargs
    assert "cap_add" not in create_kwargs


async def test_network_none_preserves_manifest_required_capabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STRIX_DOCKER_SANDBOX_NETWORK", "none")
    monkeypatch.setattr(docker_client_module, "_manifest_requires_fuse", lambda _manifest: False)
    monkeypatch.setattr(
        docker_client_module,
        "_manifest_requires_sys_admin",
        lambda _manifest: True,
    )
    client = _client()

    await client._create_container("strix-sandbox:test", manifest=Manifest())

    create_kwargs = client.docker_client.containers.create.call_args.kwargs
    assert create_kwargs["cap_add"] == ["SYS_ADMIN"]


async def test_default_network_keeps_loopback_port_publish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STRIX_DOCKER_SANDBOX_NETWORK", raising=False)
    client = _client()

    await client._create_container("strix-sandbox:test", exposed_ports=(48080,))

    create_kwargs = client.docker_client.containers.create.call_args.kwargs
    assert "network" not in create_kwargs
    assert create_kwargs["ports"] == {"48080/tcp": ("127.0.0.1", None)}
    assert "entrypoint" not in create_kwargs
    assert create_kwargs["command"] == ["tail", "-f", "/dev/null"]
    assert create_kwargs["extra_hosts"] == {"host.docker.internal": "host-gateway"}
    assert create_kwargs["cap_add"] == ["NET_ADMIN", "NET_RAW"]
