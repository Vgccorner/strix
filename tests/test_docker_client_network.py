"""Docker create arguments for isolated and default sandbox networking."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock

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


async def test_default_network_keeps_loopback_port_publish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STRIX_DOCKER_SANDBOX_NETWORK", raising=False)
    client = _client()

    await client._create_container("strix-sandbox:test", exposed_ports=(48080,))

    create_kwargs = client.docker_client.containers.create.call_args.kwargs
    assert "network" not in create_kwargs
    assert create_kwargs["ports"] == {"48080/tcp": ("127.0.0.1", None)}
