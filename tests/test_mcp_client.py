# SPDX-License-Identifier: Apache-2.0
"""Real SDK 2 stdio tests for the MCP client (no simulated SDK models)."""

import asyncio
import os
import signal
import socket
import sys
import textwrap
import time
from pathlib import Path

import mcp
import pytest

from vllm_mlx.mcp.client import MCPClient
from vllm_mlx.mcp.types import MCPServerConfig, MCPServerState, MCPTransport

SERVER_SOURCE = textwrap.dedent(
    """
    import os, sys
    from pathlib import Path
    # The MCP command policy forbids env overrides, so the fixture server is
    # handed the parent's SDK root explicitly and imports that SDK.
    sys.path.insert(0, sys.argv[2])
    from mcp.server.mcpserver import MCPServer

    Path(sys.argv[1]).write_text(str(os.getpid()))
    server = MCPServer("echo-fixture")

    @server.tool()
    def echo(text: str) -> str:
        return text

    @server.tool()
    def fail(text: str) -> str:
        raise RuntimeError("boom: " + text)

    server.run(transport="stdio")
    """
)

# Records its pid and exits before completing the MCP handshake.
EXITING_SERVER_SOURCE = textwrap.dedent(
    """
    import os, sys
    from pathlib import Path
    Path(sys.argv[1]).write_text(str(os.getpid()))
    sys.exit(3)
    """
)


def _interpreter() -> str:
    # The MCP command whitelist accepts the basename "python3" only, so use the
    # python3 installed beside this interpreter (same SDK, same prefix).
    candidate = Path(sys.executable).resolve().with_name("python3")
    assert candidate.exists(), candidate
    return str(candidate)


def _sdk_root() -> str:
    # The child must import the same SDK as this process.
    return str(Path(mcp.__file__).resolve().parents[1])


def _config(tmp_path: Path, pid_file: Path) -> MCPServerConfig:
    server = tmp_path / "echo_server.py"
    server.write_text(SERVER_SOURCE)
    return MCPServerConfig(
        name="echo",
        transport=MCPTransport.STDIO,
        command=_interpreter(),
        args=[str(server), str(pid_file), _sdk_root()],
        env=None,
        timeout=20.0,
    )


def _wait_gone(pid: int, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def _closed_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.mark.asyncio
async def test_initialize_list_and_call_echo(tmp_path):
    client = MCPClient(_config(tmp_path, tmp_path / "pid"))
    try:
        assert await client.connect()
        assert client.state == MCPServerState.CONNECTED
        assert {tool.name for tool in client.tools} == {"echo", "fail"}

        result = await client.call_tool("echo", {"text": "ok"})
        assert result.is_error is False
        assert result.content == "ok"
    finally:
        await client.disconnect()


@pytest.mark.asyncio
async def test_error_tool_sets_is_error(tmp_path):
    client = MCPClient(_config(tmp_path, tmp_path / "pid"))
    try:
        assert await client.connect()
        result = await client.call_tool("fail", {"text": "x"})
        assert result.is_error is True
    finally:
        await client.disconnect()


@pytest.mark.asyncio
async def test_missing_command_reports_failure_without_connecting(tmp_path):
    config = MCPServerConfig(
        name="missing",
        transport=MCPTransport.STDIO,
        command=_interpreter(),
        args=[str(tmp_path / "missing_server.py")],
        env=None,
        timeout=5.0,
    )
    client = MCPClient(config)
    assert await client.connect() is False
    assert client.state == MCPServerState.ERROR
    assert client.is_connected is False
    await client.disconnect()


@pytest.mark.asyncio
async def test_child_exiting_during_handshake_fails_and_leaves_no_child(tmp_path):
    server = tmp_path / "exiting_server.py"
    server.write_text(EXITING_SERVER_SOURCE)
    pid_file = tmp_path / "pid"
    client = MCPClient(
        MCPServerConfig(
            name="exiting",
            transport=MCPTransport.STDIO,
            command=_interpreter(),
            args=[str(server), str(pid_file)],
            env=None,
            timeout=10.0,
        )
    )
    try:
        assert await client.connect() is False
        assert client.state == MCPServerState.ERROR
        assert client.get_status().error
    finally:
        await client.disconnect()
    pid = int(pid_file.read_text())
    assert _wait_gone(pid), f"MCP child {pid} remained after failed connect"


@pytest.mark.asyncio
async def test_sse_connection_refused_is_reported_as_error(tmp_path):
    port = _closed_loopback_port()
    client = MCPClient(
        MCPServerConfig(
            name="refused",
            transport=MCPTransport.SSE,
            url=f"http://127.0.0.1:{port}/sse",
            timeout=5.0,
        )
    )
    try:
        assert await client.connect() is False
        assert client.state == MCPServerState.ERROR
        assert client.is_connected is False
        assert client.get_status().error
    finally:
        await client.disconnect()


@pytest.mark.asyncio
async def test_call_after_child_killed_mid_session_fails_without_hanging(tmp_path):
    pid_file = tmp_path / "pid"
    client = MCPClient(_config(tmp_path, pid_file))
    try:
        assert await client.connect()
        pid = int(pid_file.read_text())
        os.kill(pid, signal.SIGKILL)

        result = await asyncio.wait_for(
            client.call_tool("echo", {"text": "after-kill"}, timeout=5.0),
            timeout=30.0,
        )
        assert result.is_error is True
        assert result.content is None
    finally:
        await client.disconnect()


@pytest.mark.asyncio
async def test_disconnect_stops_child_process(tmp_path):
    pid_file = tmp_path / "pid"
    client = MCPClient(_config(tmp_path, pid_file))
    pid = None
    try:
        assert await client.connect()
        pid = int(pid_file.read_text())
    finally:
        await client.disconnect()

    assert client.is_connected is False
    assert pid is not None
    assert _wait_gone(pid), f"MCP child {pid} survived disconnect"
