"""
Unit tests for serving one Kaia to many clients.

Kaia started as a stdio MCP server, so every Claude Code session launched its
own copy and each copy loaded the whole index into memory. These tests cover
the pieces that let one long-running Kaia serve every session over HTTP:
choosing the transport from the command line, keeping searches off the event
loop, keeping startup messages off standard output, and two clients sharing
one server and one vector store.

The vector store is a fake, so no model or index is loaded.
"""

import asyncio
import io
import socket
import threading
import time
from contextlib import redirect_stdout
from typing import Any

import pytest
import uvicorn

from kaia import mcp_server
from kaia.mcp_server import KaiaMCPServer, build_http_app, parse_args

pytestmark = pytest.mark.unit


class FakeStore:
    """A vector store that answers instantly, or slowly when asked to, and counts its queries."""

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.queries = 0
        self.active = 0
        self.most_active = 0
        self._lock = threading.Lock()

    def query(
        self, query: str, n_results: int = 10, filters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Return one result naming the query, after the configured delay."""
        with self._lock:
            self.queries += 1
            self.active += 1
            self.most_active = max(self.most_active, self.active)
        time.sleep(self.delay)
        with self._lock:
            self.active -= 1
        return [
            {
                "content": f"answer to {query}",
                "metadata": {
                    "repository": "marcus",
                    "file_path": "a.py",
                    "chunk_type": "doc",
                },
                "distance": 0.1,
            }
        ]

    def count(self) -> int:
        """Pretend the index holds one chunk."""
        return 1


def free_port() -> int:
    """Return a TCP port nothing is listening on."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestParseArgs:
    """Test suite for choosing how Kaia serves."""

    def test_default_is_stdio(self) -> None:
        """With no options Kaia serves over stdio, as every existing config expects."""
        args = parse_args([])
        assert args.http is False

    def test_http_takes_host_and_port(self) -> None:
        """--http serves over HTTP on the given host and port."""
        args = parse_args(["--http", "--host", "127.0.0.1", "--port", "8765"])
        assert (args.http, args.host, args.port) == (True, "127.0.0.1", 8765)

    def test_http_defaults_to_localhost(self) -> None:
        """The shared server listens only on this machine unless told otherwise."""
        args = parse_args(["--http"])
        assert args.host == "127.0.0.1"


class TestSearchOffTheLoop:
    """Test suite for keeping one client's search from freezing the others."""

    async def test_a_slow_search_does_not_block_the_event_loop(self) -> None:
        """While a slow search runs, other work on the event loop still runs."""
        server = KaiaMCPServer(repo_roots=[], vector_store=FakeStore(delay=0.3))
        ticks = 0

        async def tick() -> None:
            nonlocal ticks
            for _ in range(10):
                await asyncio.sleep(0.02)
                ticks += 1

        await asyncio.gather(server._search_codebase({"query": "x"}), tick())
        assert ticks == 10

    async def test_searches_reach_the_store_one_at_a_time(self) -> None:
        """Concurrent searches are queued so the store never runs two at once."""
        store = FakeStore(delay=0.05)
        server = KaiaMCPServer(repo_roots=[], vector_store=store)
        await asyncio.gather(
            *(server._search_codebase({"query": f"q{i}"}) for i in range(4))
        )
        assert (store.queries, store.most_active) == (4, 1)


class TestStartupMessages:
    """Test suite for keeping startup chatter off the stdio protocol channel."""

    def test_announce_writes_nothing_to_stdout(self) -> None:
        """Startup messages go to stderr; stdout carries only MCP messages."""
        out = io.StringIO()
        with redirect_stdout(out):
            mcp_server.announce(FakeStore(), [])
        assert out.getvalue() == ""


class TestSharedHTTPServer:
    """Test suite for two clients sharing one Kaia over HTTP."""

    def test_two_clients_share_one_server_and_one_store(self) -> None:
        """Two MCP clients list the tools and search through the same server and store."""
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        store = FakeStore()
        server = KaiaMCPServer(repo_roots=[], vector_store=store)
        port = free_port()
        config = uvicorn.Config(
            build_http_app(server), host="127.0.0.1", port=port, log_level="warning"
        )
        web = uvicorn.Server(config)
        thread = threading.Thread(target=web.run, daemon=True)
        thread.start()
        try:
            for _ in range(100):
                if web.started:
                    break
                time.sleep(0.05)

            async def one_client(name: str) -> tuple[int, str]:
                async with streamablehttp_client(f"http://127.0.0.1:{port}/mcp") as (
                    read,
                    write,
                    _,
                ):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        tools = await session.list_tools()
                        result = await session.call_tool(
                            "search_codebase", {"query": name}
                        )
                        return len(tools.tools), result.content[0].text

            async def both() -> list[tuple[int, str]]:
                return list(
                    await asyncio.gather(one_client("first"), one_client("second"))
                )

            results = asyncio.run(both())
        finally:
            web.should_exit = True
            thread.join(timeout=5)

        assert [n for n, _ in results] == [4, 4]
        assert (
            "answer to first" in results[0][1] and "answer to second" in results[1][1]
        )
        assert store.queries == 2


class TestWarmUp:
    """Test suite for loading the index before the first client arrives."""

    def test_warm_up_runs_one_search(self) -> None:
        """Warming up sends one search through the store, so its index is loaded once, at start."""
        store = FakeStore()
        mcp_server.warm_up(store)
        assert store.queries == 1
