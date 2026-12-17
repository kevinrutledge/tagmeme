"""Tests for the read-only tagmeme MCP server."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from tagmeme.mcp_server import create_server
from tagmeme.profile import VoiceProfile, save_profile


def test_mcp_server_registers_read_only_tools_and_emits_no_stdout(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    fitted_profile: VoiceProfile,
    target_corpus: tuple[str, ...],
    contrast_corpus: tuple[str, ...],
) -> None:
    profiles_dir = tmp_path / "profiles"
    save_profile(fitted_profile, profiles_dir / "mcp-demo.json")

    server = create_server(profiles_dir=profiles_dir)

    async def exercise_server() -> tuple[list[Any], Any, Any, Any]:
        tools = await server.list_tools()
        listed = await server.call_tool("list_profiles", {})
        inspected = await server.call_tool("inspect_features", {"text": target_corpus[5]})
        scored = await server.call_tool(
            "score_draft",
            {
                "text": contrast_corpus[5],
                "profile": "mcp-demo",
                "prior_text": contrast_corpus[5],
            },
        )
        return tools, listed, inspected, scored

    tools, listed, inspected, scored = asyncio.run(exercise_server())

    # Stdio JSON-RPC breaks if a server writes stray bytes to stdout.
    captured = capsys.readouterr()
    assert captured.out == ""

    tool_names = {tool.name for tool in tools}
    assert tool_names == {"list_profiles", "inspect_features", "score_draft"}
    for tool in tools:
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False

    assert listed.structured_content is not None
    assert listed.structured_content["profiles"][0]["name"] == fitted_profile.name

    assert inspected.structured_content is not None
    assert inspected.structured_content["word_count"] > 0
    assert "nominalization_rate" in inspected.structured_content["features"]

    assert scored.structured_content is not None
    assert scored.structured_content["profile_name"] == fitted_profile.name
    assert len(scored.structured_content["deviations"]) >= 1
    warning_codes = {item["code"] for item in scored.structured_content["warnings"]}
    assert "insufficient_change" in warning_codes


def test_mcp_server_rejects_path_traversal_profile_name(tmp_path: Path) -> None:
    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir(parents=True)
    server = create_server(profiles_dir=profiles_dir)

    async def call_invalid() -> Any:
        return await server.call_tool(
            "score_draft",
            {"text": "Short sentence.", "profile": "../secret"},
        )

    with pytest.raises(ToolError, match="Invalid profile name"):
        asyncio.run(call_invalid())


def test_mcp_stdio_entrypoint_handles_jsonrpc_handshake(
    tmp_path: Path,
    fitted_profile: VoiceProfile,
) -> None:
    profiles_dir = tmp_path / "profiles"
    save_profile(fitted_profile, profiles_dir / "stdio-demo.json")

    init_msg = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "pytest", "version": "0.1.0"},
        },
    }
    initialized_msg = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    list_msg = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}

    # Drive the stdio handshake sequentially so stdin stays open until id=2 responds.
    with subprocess.Popen(
        [sys.executable, "-m", "tagmeme.mcp_server", "--profiles-dir", str(profiles_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(init_msg) + "\n")
        proc.stdin.flush()
        init_line = proc.stdout.readline()
        assert init_line.strip()
        init_resp = json.loads(init_line)
        assert init_resp["id"] == 1

        proc.stdin.write(json.dumps(initialized_msg) + "\n")
        proc.stdin.write(json.dumps(list_msg) + "\n")
        proc.stdin.flush()
        list_line = proc.stdout.readline()
        assert list_line.strip()
        list_resp = json.loads(list_line)
        assert list_resp["id"] == 2
        tool_names = {tool["name"] for tool in list_resp["result"]["tools"]}
        assert tool_names == {"list_profiles", "inspect_features", "score_draft"}

        proc.stdin.close()
        proc.wait(timeout=15)
        assert proc.returncode == 0
