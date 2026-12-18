"""Verify the README SVG stylometry figure stays aligned with profiles/technical-demo.json."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path


def _load_renderer() -> types.ModuleType:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "render_figure.py"
    spec = importlib.util.spec_from_file_location("render_figure", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_svg_figure_matches_committed_artifact_and_demo_profile() -> None:
    renderer = _load_renderer()
    svg = renderer.render_svg()

    for expected in ("+0.82", "-0.07", "surface_only", "4.1 MS", "16.8", "38.5"):
        assert expected in svg

    committed = (
        Path(__file__).resolve().parent.parent / "docs" / "figures" / "directional-axis-and-referee.svg"
    )
    assert committed.exists()
    assert committed.read_text(encoding="utf-8") == svg
