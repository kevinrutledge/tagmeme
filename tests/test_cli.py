"""CLI tests for `tagmeme fit`, `tagmeme score`, and `tagmeme inspect`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tagmeme.cli import main


def write_corpus_dir(directory: Path, texts: tuple[str, ...]) -> None:
    """Write numbered Markdown files into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    for index, content in enumerate(texts, start=1):
        (directory / f"doc_{index:02d}.md").write_text(content, encoding="utf-8")


def test_cli_fit_score_and_inspect_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    target_corpus: tuple[str, ...],
    contrast_corpus: tuple[str, ...],
) -> None:
    target_dir = tmp_path / "target"
    contrast_dir = tmp_path / "contrast"
    write_corpus_dir(target_dir, target_corpus[:5])
    write_corpus_dir(contrast_dir, contrast_corpus[:5])

    profile_path = tmp_path / "demo.json"
    fit_exit = main(
        [
            "fit",
            "--name",
            "cli-demo",
            "--target",
            str(target_dir),
            "--contrast",
            str(contrast_dir),
            "--output",
            str(profile_path),
        ]
    )
    assert fit_exit == 0
    assert profile_path.is_file()
    capsys.readouterr()

    draft_path = tmp_path / "draft.md"
    draft_path.write_text(contrast_corpus[5], encoding="utf-8")

    score_exit = main(
        [
            "score",
            "--profile",
            str(profile_path),
            str(draft_path),
            "--prior",
            str(draft_path),
            "--json",
        ]
    )
    assert score_exit == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["profile_name"] == "cli-demo"
    assert payload["word_count"] > 0
    assert len(payload["deviations"]) >= 1
    warning_codes = {item["code"] for item in payload["warnings"]}
    assert "insufficient_change" in warning_codes

    inspect_exit = main(["inspect", str(draft_path), "--json"])
    assert inspect_exit == 0

    inspect_payload = json.loads(capsys.readouterr().out)
    assert inspect_payload["sentence_count"] >= 2
    assert "em_dash_rate" in inspect_payload["features"]


def test_cli_score_text_output_is_readable(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    target_corpus: tuple[str, ...],
    contrast_corpus: tuple[str, ...],
) -> None:
    target_dir = tmp_path / "target"
    contrast_dir = tmp_path / "contrast"
    write_corpus_dir(target_dir, target_corpus[:4])
    write_corpus_dir(contrast_dir, contrast_corpus[:4])

    profile_path = tmp_path / "readable.json"
    assert (
        main(
            [
                "fit",
                "--name",
                "readable",
                "--target",
                str(target_dir),
                "--contrast",
                str(contrast_dir),
                "--output",
                str(profile_path),
            ]
        )
        == 0
    )
    capsys.readouterr()

    draft_path = tmp_path / "draft.md"
    draft_path.write_text(target_corpus[5], encoding="utf-8")

    assert main(["score", "--profile", str(profile_path), str(draft_path)]) == 0
    output = capsys.readouterr().out
    assert "Profile: readable" in output
    assert "Burrows's Delta:" in output
    assert "Cosine Delta:" in output
    assert "Directional Axis:" in output
