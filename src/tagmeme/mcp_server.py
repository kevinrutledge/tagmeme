"""Read-only Model Context Protocol (MCP) stdio server for tagmeme."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from tagmeme.cli import feature_report_to_dict, score_report_to_dict
from tagmeme.features import extract_features
from tagmeme.ir import DEFAULT_SPACY_MODEL, parse_document
from tagmeme.profile import VoiceProfile, load_profile
from tagmeme.scoring import DEFAULT_EFFECT_THRESHOLD, score_text

__all__ = [
    "DEFAULT_PROFILES_DIR",
    "PROFILES_ENV_VAR",
    "create_server",
    "main",
    "resolve_profile_path",
]

# Environment variable overriding the directory searched for fitted profile JSON files.
PROFILES_ENV_VAR = "TAGMEME_PROFILES_DIR"

# Default relative directory checked for fitted voice profiles when no override is supplied.
DEFAULT_PROFILES_DIR = Path("profiles")

# Number of top separating features summarized for each entry returned by `list_profiles`.
LIST_PROFILES_TOP_FEATURES = 5

# Shared annotations advertising that every exposed tool is read-only and local.
READ_ONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


def default_profiles_dir() -> Path:
    """Resolve the active profiles directory from env override or current workspace."""
    env_override = os.environ.get(PROFILES_ENV_VAR)
    if env_override:
        return Path(env_override).expanduser().resolve()
    return DEFAULT_PROFILES_DIR.resolve()


def resolve_profile_path(profiles_dir: Path, profile_name: str) -> Path:
    """Resolve ``profile_name`` strictly inside ``profiles_dir`` without path traversal.

    Args:
        profiles_dir: Directory containing fitted ``*.json`` profile files.
        profile_name: Profile stem (``"technical-demo"``) or filename (``"technical-demo.json"``).

    Returns:
        Resolved path to the profile JSON file inside ``profiles_dir``.

    Raises:
        ValueError: If ``profile_name`` contains path separators or escapes ``profiles_dir``.
        FileNotFoundError: If no matching profile file exists.
    """
    cleaned = profile_name.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ValueError(f"Invalid profile name '{profile_name}': must be a plain profile name.")

    filename = cleaned if cleaned.endswith(".json") else f"{cleaned}.json"
    base_dir = profiles_dir.resolve()
    candidate = (base_dir / filename).resolve()

    if candidate.parent != base_dir:
        raise ValueError(f"Profile '{profile_name}' resolves outside '{base_dir}'.")

    if not candidate.is_file():
        raise FileNotFoundError(f"Profile '{profile_name}' was not found in '{base_dir}'.")

    return candidate


def summarize_profile(profile: VoiceProfile, file_path: Path) -> dict[str, Any]:
    """Build a compact JSON summary for one profile entry in ``list_profiles``."""
    ranked = sorted(profile.feature_stats, key=lambda stat: abs(stat.cohens_d), reverse=True)
    return {
        "name": profile.name,
        "id": file_path.stem,
        "target_doc_count": profile.target_doc_count,
        "contrast_doc_count": profile.contrast_doc_count,
        "spacy_model": profile.spacy_model,
        "top_separating_features": [
            {
                "name": stat.name,
                "category": stat.category,
                "cohens_d": round(stat.cohens_d, 4),
            }
            for stat in ranked[:LIST_PROFILES_TOP_FEATURES]
        ],
    }


def create_server(profiles_dir: Path | None = None) -> MCPServer[Any]:
    """Create a read-only ``MCPServer`` exposing tagmeme's diagnostic tools.

    Never writes to stdout so stdio JSON-RPC framing stays intact.

    Args:
        profiles_dir: Directory containing fitted ``*.json`` voice profiles.

    Returns:
        Configured ``MCPServer`` instance with ``list_profiles``,
        ``inspect_features``, and ``score_draft`` registered.
    """
    active_dir = (profiles_dir if profiles_dir is not None else default_profiles_dir()).resolve()
    server: MCPServer[Any] = MCPServer(
        name="tagmeme",
        instructions=(
            "Deterministic stylometric prose diagnostics. Call list_profiles to discover "
            "available voice profiles, inspect_features for raw structural and surface "
            "metrics, and score_draft to measure directional contrast and referee warnings."
        ),
    )

    @server.tool(
        name="list_profiles",
        description="List available fitted voice profiles with document counts and top separating features.",
        annotations=READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    def list_profiles() -> dict[str, Any]:
        entries: list[dict[str, Any]] = []
        if active_dir.is_dir():
            for json_path in sorted(active_dir.glob("*.json")):
                try:
                    profile = load_profile(json_path)
                except (OSError, ValueError, KeyError):
                    continue
                entries.append(summarize_profile(profile, json_path))

        return {
            "profiles_dir": str(active_dir),
            "profiles": entries,
        }

    @server.tool(
        name="inspect_features",
        description=(
            "Extract all 14 deterministic structural and surface stylometric features "
            "from prose text along with one-based sentence locations."
        ),
        annotations=READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    def inspect_features(text: str) -> dict[str, Any]:
        document = parse_document(text, model_name=DEFAULT_SPACY_MODEL)
        report = extract_features(document)
        return feature_report_to_dict(report)

    @server.tool(
        name="score_draft",
        description=(
            "Score prose text against a fitted voice profile using Burrows's Delta, "
            "Cosine Delta, directional contrast projection, k-NN rarity, foregrounded "
            "deviations, and anti-gaming referee warnings."
        ),
        annotations=READ_ONLY_ANNOTATIONS,
        structured_output=True,
    )
    def score_draft(
        text: str,
        profile: str,
        prior_text: str | None = None,
        effect_threshold: float = DEFAULT_EFFECT_THRESHOLD,
    ) -> dict[str, Any]:
        try:
            profile_path = resolve_profile_path(active_dir, profile)
            loaded_profile = load_profile(profile_path)
        except (FileNotFoundError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

        report = score_text(
            text=text,
            profile=loaded_profile,
            prior_text=prior_text,
            effect_threshold=effect_threshold,
        )
        return score_report_to_dict(report)

    return server


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for the ``tagmeme-mcp`` stdio server executable."""
    parser = argparse.ArgumentParser(
        prog="tagmeme-mcp",
        description="Run the read-only tagmeme MCP server over stdio.",
    )
    parser.add_argument(
        "--profiles-dir",
        type=Path,
        default=None,
        help="Directory containing fitted VoiceProfile JSON files.",
    )
    args = parser.parse_args(argv)

    server = create_server(profiles_dir=args.profiles_dir)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
