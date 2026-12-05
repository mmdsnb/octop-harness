"""Unit tests for the ``browser_use`` built-in tool (backed by ``agent-browser``)."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

import octop_harness.builtin.tools.browser_use  # noqa: F401
from octop_harness.builtin.tools.browser_use import browser_use

_mod = sys.modules["octop_harness.builtin.tools.browser_use"]


@pytest.fixture(autouse=True)
def _public_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hostnames in these tests resolve to public IPs; private literals still fail."""
    import socket

    def fake_getaddrinfo(host: str, port: int, *_args: Any, **_kwargs: Any) -> list[Any]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.8.8", port or 0))]

    monkeypatch.setattr("octop_harness.security.ssrf.socket.getaddrinfo", fake_getaddrinfo)


@pytest.fixture(autouse=True)
def _reset_history() -> Iterator[None]:
    _mod._reset_history_for_tests()
    yield
    _mod._reset_history_for_tests()


class _FakeIdle:
    def __init__(self) -> None:
        self.started = 0
        self.finished = 0

    def activity_started(self) -> None:
        self.started += 1

    def activity_finished(self) -> None:
        self.finished += 1


class TestParsingAndGuards:
    async def test_empty_command_rejected(self) -> None:
        res = json.loads(await browser_use.ainvoke({"command": "   "}))
        assert res["success"] is False
        assert "empty" in res["error"]

    async def test_bad_quoting_rejected(self) -> None:
        res = json.loads(await browser_use.ainvoke({"command": 'fill @e1 "unterminated'}))
        assert res["success"] is False
        assert "quoting" in res["error"]

    async def test_profile_traversal_rejected(self) -> None:
        res = json.loads(await browser_use.ainvoke({"command": "open https://example.com", "profile": "../evil"}))
        assert res["success"] is False
        assert "profile" in res["error"]

    async def test_disallowed_flags_rejected(self) -> None:
        for cmd in (
            "--cdp 9222 snapshot -i",
            "snapshot --session=other -i",
            "open https://example.com --profile=other",
            "connect 9222",
        ):
            res = json.loads(await browser_use.ainvoke({"command": cmd, "profile": "user-1"}))
            assert res["success"] is False
            assert "managed automatically" in res["error"]

    async def test_ssrf_blocks_loopback_navigation(self) -> None:
        for cmd in (
            "open http://127.0.0.1:8088/api/health",
            "goto http://localhost:5432/",
            "tab new http://127.0.0.1/secret",
            "read http://127.0.0.1/internal",
        ):
            res = json.loads(await browser_use.ainvoke({"command": cmd, "profile": "user-1"}))
            assert res["success"] is False

    async def test_screenshot_parent_traversal_rejected(self) -> None:
        for cmd in (
            "screenshot ../escape.png",
            "screenshot --screenshot-dir ../escape",
            "screenshot --screenshot-dir=../escape",
        ):
            res = json.loads(await browser_use.ainvoke({"command": cmd, "profile": "user-1"}))
            assert res["success"] is False
            assert ".." in res["error"]


class TestExecution:
    async def test_missing_binary_returns_envelope(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_mod, "_find_agent_browser", lambda: None)
        res = json.loads(await browser_use.ainvoke({"command": "snapshot -i", "profile": "user-1"}))
        assert res["success"] is False
        assert "agent-browser binary not found" in res["error"]

    async def test_strips_leading_binary_and_passes_cdp_and_idle(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        idle = _FakeIdle()
        captured: list[dict[str, Any]] = []

        async def fake_ensure(profile: str) -> tuple[int, Any]:
            assert profile == "user-1"
            return 9333, idle

        async def fake_exec(
            binary: str,
            *,
            session_name: str,
            cdp_port: int,
            cli_args: list[str],
            env: dict[str, str],
            timeout: float,
        ) -> tuple[int, str, str]:
            captured.append(
                {
                    "binary": binary,
                    "session_name": session_name,
                    "cdp_port": cdp_port,
                    "cli_args": cli_args,
                    "shots_dir": env.get("AGENT_BROWSER_SCREENSHOT_DIR"),
                    "timeout": timeout,
                }
            )
            return 0, '- button "Publish" [ref=e1]\n', ""

        monkeypatch.setattr(_mod, "_find_agent_browser", lambda: "/usr/local/bin/agent-browser")
        monkeypatch.setattr(_mod, "_ensure_cdp_port", fake_ensure)
        monkeypatch.setattr(_mod, "_exec_agent_browser", fake_exec)
        monkeypatch.setattr(_mod, "_screenshots_dir", lambda: tmp_path)

        res = json.loads(await browser_use.ainvoke({"command": "agent-browser snapshot -i", "profile": "user-1"}))
        assert res["success"] is True
        assert res["action"] == "snapshot"
        assert "Publish" in res["content"]
        assert res["total_actions_in_session"] == 1
        assert idle.started == 1
        assert idle.finished == 1
        assert captured == [
            {
                "binary": "/usr/local/bin/agent-browser",
                "session_name": "octop-user-1",
                "cdp_port": 9333,
                "cli_args": ["snapshot", "-i"],
                "shots_dir": str(tmp_path),
                "timeout": 120.0,
            }
        ]

    async def test_stale_cdp_auto_recovers_once(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        ensure_calls = 0
        exec_calls = 0
        close_mock = AsyncMock(return_value="closed")

        async def fake_ensure(profile: str) -> tuple[int, Any]:
            nonlocal ensure_calls
            ensure_calls += 1
            return 9222 + ensure_calls, None

        async def fake_exec(*_args: Any, **_kwargs: Any) -> tuple[int, str, str]:
            nonlocal exec_calls
            exec_calls += 1
            if exec_calls == 1:
                return 1, "", "Error: ECONNREFUSED connecting to CDP"
            return 0, "https://example.com", ""

        monkeypatch.setattr(_mod, "_find_agent_browser", lambda: "/usr/local/bin/agent-browser")
        monkeypatch.setattr(_mod, "_ensure_cdp_port", fake_ensure)
        monkeypatch.setattr(_mod, "_exec_agent_browser", fake_exec)
        monkeypatch.setattr(_mod, "_close_profile_browser", close_mock)
        monkeypatch.setattr(_mod, "_screenshots_dir", lambda: tmp_path)

        res = json.loads(await browser_use.ainvoke({"command": "get url", "profile": "user-1"}))
        assert res["success"] is True
        assert res["content"] == "https://example.com"
        assert ensure_calls == 2
        assert exec_calls == 2
        close_mock.assert_awaited_once_with("user-1", kill=False, binary="/usr/local/bin/agent-browser")

    async def test_screenshot_returns_multimodal_blocks(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        shot = tmp_path / "shot.png"
        shot.write_bytes(b"\x89PNG\r\n\x1a\nfake")

        async def fake_ensure(_profile: str) -> tuple[int, Any]:
            return 9222, None

        async def fake_exec(*_args: Any, **_kwargs: Any) -> tuple[int, str, str]:
            return 0, f"Screenshot saved to {shot}\n[1] button Publish", ""

        monkeypatch.setattr(_mod, "_find_agent_browser", lambda: "/usr/local/bin/agent-browser")
        monkeypatch.setattr(_mod, "_ensure_cdp_port", fake_ensure)
        monkeypatch.setattr(_mod, "_exec_agent_browser", fake_exec)
        monkeypatch.setattr(_mod, "_screenshots_dir", lambda: tmp_path)

        blocks = await browser_use.ainvoke({"command": "screenshot --annotate", "profile": "user-1"})
        assert isinstance(blocks, list)
        assert len(blocks) == 2
        assert blocks[0]["type"] == "image"
        assert blocks[0]["path"] == str(shot.absolute())
        assert blocks[1]["type"] == "text"
        assert "[1] button Publish" in blocks[1]["text"]

    async def test_close_command_delegates_to_profile_cleanup(self, monkeypatch: pytest.MonkeyPatch) -> None:
        close_mock = AsyncMock(return_value="Closed browser session for profile 'user-1' (Chrome terminated).")
        monkeypatch.setattr(_mod, "_find_agent_browser", lambda: "/usr/local/bin/agent-browser")
        monkeypatch.setattr(_mod, "_close_profile_browser", close_mock)

        res = json.loads(await browser_use.ainvoke({"command": "close --kill", "profile": "user-1"}))
        assert res["success"] is True
        assert res["metadata"]["kill"] is True
        close_mock.assert_awaited_once_with("user-1", kill=True, binary="/usr/local/bin/agent-browser")
