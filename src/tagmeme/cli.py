"""Command-line interface for fitting voice profiles and scoring drafts."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tagmeme.features import FEATURE_SPECS, FeatureReport, extract_features
from tagmeme.ir import DEFAULT_SPACY_MODEL, parse_document
from tagmeme.profile import VoiceProfile, fit_profile, load_profile, save_profile
from tagmeme.scoring import (
    DEFAULT_EFFECT_THRESHOLD,
    ScoreReport,
    score_text,
)

__all__ = [
    "SUPPORTED_TEXT_EXTENSIONS",
    "build_parser",
    "feature_report_to_dict",
    "format_feature_report",
    "format_score_report",
    "main",
    "score_report_to_dict",
]

# File extensions collected automatically when a directory is passed to `tagmeme fit`.
SUPPORTED_TEXT_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".rst"})

# Number of top separating features printed after `tagmeme fit`.
FIT_SUMMARY_TOP_FEATURES = 5


def score_report_to_dict(report: ScoreReport) -> dict[str, Any]:
    """Convert a ``ScoreReport`` into a plain JSON-serializable dictionary."""
    return {
        "profile_name": report.profile_name,
        "word_count": report.word_count,
        "sentence_count": report.sentence_count,
        "paragraph_count": report.paragraph_count,
        "metrics": {
            "burrows_delta": round(report.burrows_delta, 4),
            "cosine_delta": round(report.cosine_delta, 4),
            "axis_projection": round(report.axis_projection, 4),
            "axis_position": round(report.axis_position, 4),
            "rarity_percentile": round(report.rarity_percentile, 2),
        },
        "deviations": [
            {
                "name": item.name,
                "category": item.category,
                "direction": item.direction,
                "draft_value": round(item.draft_value, 4),
                "target_mean": round(item.target_mean, 4),
                "contrast_mean": round(item.contrast_mean, 4),
                "z_score": round(item.z_score, 4),
                "cohens_d": round(item.cohens_d, 4),
                "away_magnitude": round(item.away_magnitude, 4),
                "sentences": list(item.locations),
            }
            for item in report.deviations
        ],
        "warnings": [
            {
                "code": warning.code,
                "severity": warning.severity,
                "message": warning.message,
                "evidence": list(warning.evidence),
            }
            for warning in report.warnings
        ],
        "feature_values": {name: round(value, 4) for name, value in report.feature_values.items()},
    }


def feature_report_to_dict(report: FeatureReport) -> dict[str, Any]:
    """Convert a ``FeatureReport`` into a plain JSON-serializable dictionary."""
    features_payload: dict[str, dict[str, Any]] = {}
    for spec in FEATURE_SPECS:
        features_payload[spec.name] = {
            "category": spec.category,
            "unit": spec.unit,
            "value": round(report.values[spec.name], 4),
            "sentences": list(report.locations[spec.name]),
        }

    return {
        "word_count": report.word_count,
        "sentence_count": report.sentence_count,
        "paragraph_count": report.paragraph_count,
        "features": features_payload,
    }


def collect_corpus_texts(paths: Sequence[Path], label: str) -> list[str]:
    """Read prose files from a mix of file and directory paths in deterministic order."""
    collected_files: list[Path] = []
    for raw_path in paths:
        if not raw_path.exists():
            raise FileNotFoundError(f"{label} path does not exist: {raw_path}")

        if raw_path.is_dir():
            nested = sorted(
                item
                for item in raw_path.rglob("*")
                if item.is_file() and item.suffix.lower() in SUPPORTED_TEXT_EXTENSIONS
            )
            collected_files.extend(nested)
        else:
            collected_files.append(raw_path)

    if not collected_files:
        raise ValueError(f"No readable prose files found for {label} corpus.")

    return [file_path.read_text(encoding="utf-8") for file_path in collected_files]


def read_draft_text(path_arg: str | None) -> str:
    """Read draft text from a file path, or from stdin when omitted or ``'-'``."""
    if path_arg is None or path_arg == "-":
        return sys.stdin.read()

    draft_path = Path(path_arg)
    if not draft_path.is_file():
        raise FileNotFoundError(f"Draft file not found: {draft_path}")

    return draft_path.read_text(encoding="utf-8")


def format_fit_summary(profile: VoiceProfile, output_path: Path) -> str:
    """Format a concise summary after fitting and saving a ``VoiceProfile``."""
    ranked_stats = sorted(profile.feature_stats, key=lambda stat: abs(stat.cohens_d), reverse=True)
    lines = [
        f"Saved profile '{profile.name}' -> {output_path}",
        f"Documents: {profile.target_doc_count} target, {profile.contrast_doc_count} contrast",
        "Top separating features (Cohen's d, target - contrast):",
    ]
    for stat in ranked_stats[:FIT_SUMMARY_TOP_FEATURES]:
        lines.append(
            f"  - {stat.name} [{stat.category}]: d={stat.cohens_d:+.2f} "
            f"(target={stat.target_mean:.2f}, contrast={stat.contrast_mean:.2f}, p={stat.p_value:.3g})"
        )
    return "\n".join(lines)


def format_score_report(report: ScoreReport) -> str:
    """Format a ``ScoreReport`` as a compact human-readable terminal report."""
    lines = [
        f"Profile: {report.profile_name}",
        (
            f"Length: {report.word_count} words, {report.sentence_count} sentences, "
            f"{report.paragraph_count} paragraphs"
        ),
        f"Burrows's Delta:  {report.burrows_delta:.3f}",
        f"Cosine Delta:     {report.cosine_delta:.3f}",
        f"Directional Axis: {report.axis_projection:+.3f} (position={report.axis_position:.2f}, target=1.00)",
        f"Rarity:           {report.rarity_percentile:.1f}th percentile vs. target corpus",
    ]

    if report.deviations:
        lines.append("")
        lines.append("Deviations away from target:")
        for item in report.deviations:
            sentence_list = ", ".join(str(num) for num in item.locations) if item.locations else "doc"
            lines.append(
                f"  - {item.name} [{item.category}] {item.direction}: "
                f"draft={item.draft_value:.2f}, target={item.target_mean:.2f}, "
                f"contrast={item.contrast_mean:.2f}, d={item.cohens_d:+.2f} "
                f"(sentences: {sentence_list})"
            )
    else:
        lines.append("")
        lines.append("Deviations away from target: none above threshold.")

    if report.warnings:
        lines.append("")
        lines.append("Referee warnings:")
        for warning in report.warnings:
            evidence_text = "; ".join(warning.evidence)
            lines.append(f"  - [{warning.code}] {warning.message} ({evidence_text})")

    return "\n".join(lines)


def format_feature_report(report: FeatureReport) -> str:
    """Format a ``FeatureReport`` grouped by structural and surface features."""
    lines = [
        (
            f"Length: {report.word_count} words, {report.sentence_count} sentences, "
            f"{report.paragraph_count} paragraphs"
        )
    ]

    for category in ("structural", "surface"):
        lines.append("")
        lines.append(f"{category.capitalize()} features:")
        for spec in FEATURE_SPECS:
            if spec.category != category:
                continue
            value = report.values[spec.name]
            locations = report.locations[spec.name]
            loc_str = ", ".join(str(num) for num in locations) if locations else "-"
            lines.append(f"  - {spec.name}: {value:.3f} {spec.unit} (sentences: {loc_str})")

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ``tagmeme`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="tagmeme",
        description="Deterministic stylometric prose diagnostics and directional contrast scoring.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    fit_parser = subparsers.add_parser(
        "fit",
        help="Fit a VoiceProfile JSON from target and contrast prose corpora.",
    )
    fit_parser.add_argument("--name", required=True, help="Human-readable profile name.")
    fit_parser.add_argument(
        "--target",
        required=True,
        nargs="+",
        type=Path,
        help="Target corpus directory or file paths.",
    )
    fit_parser.add_argument(
        "--contrast",
        required=True,
        nargs="+",
        type=Path,
        help="Contrast corpus directory or file paths.",
    )
    fit_parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination path for the fitted profile JSON.",
    )
    fit_parser.add_argument(
        "--spacy-model",
        default=DEFAULT_SPACY_MODEL,
        help=f"spaCy pipeline name (default: {DEFAULT_SPACY_MODEL}).",
    )

    score_parser = subparsers.add_parser(
        "score",
        help="Score a draft against a fitted VoiceProfile.",
    )
    score_parser.add_argument("--profile", required=True, type=Path, help="Path to profile JSON.")
    score_parser.add_argument(
        "draft",
        nargs="?",
        default=None,
        help="Path to draft file, or '-' / omitted to read from stdin.",
    )
    score_parser.add_argument(
        "--prior",
        type=Path,
        default=None,
        help="Optional prior revision file to evaluate surface-only or minimal edits.",
    )
    score_parser.add_argument(
        "--effect-threshold",
        type=float,
        default=DEFAULT_EFFECT_THRESHOLD,
        help=f"Minimum |Cohen's d| for foregrounding deviations (default: {DEFAULT_EFFECT_THRESHOLD}).",
    )
    score_parser.add_argument("--json", action="store_true", help="Emit structured JSON output.")

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect all 14 structural and surface features of a draft.",
    )
    inspect_parser.add_argument(
        "draft",
        nargs="?",
        default=None,
        help="Path to draft file, or '-' / omitted to read from stdin.",
    )
    inspect_parser.add_argument(
        "--spacy-model",
        default=DEFAULT_SPACY_MODEL,
        help=f"spaCy pipeline name (default: {DEFAULT_SPACY_MODEL}).",
    )
    inspect_parser.add_argument("--json", action="store_true", help="Emit structured JSON output.")

    return parser


def run_fit_command(args: argparse.Namespace) -> int:
    """Execute the `tagmeme fit` subcommand."""
    target_texts = collect_corpus_texts(args.target, "Target")
    contrast_texts = collect_corpus_texts(args.contrast, "Contrast")

    profile = fit_profile(
        name=args.name,
        target_texts=target_texts,
        contrast_texts=contrast_texts,
        model_name=args.spacy_model,
    )
    save_profile(profile, args.output)
    print(format_fit_summary(profile, args.output))
    return 0


def run_score_command(args: argparse.Namespace) -> int:
    """Execute the `tagmeme score` subcommand."""
    profile = load_profile(args.profile)
    draft_text = read_draft_text(args.draft)
    prior_text = args.prior.read_text(encoding="utf-8") if args.prior is not None else None

    report = score_text(
        text=draft_text,
        profile=profile,
        prior_text=prior_text,
        effect_threshold=args.effect_threshold,
    )
    if args.json:
        print(json.dumps(score_report_to_dict(report), indent=2))
    else:
        print(format_score_report(report))
    return 0


def run_inspect_command(args: argparse.Namespace) -> int:
    """Execute the `tagmeme inspect` subcommand."""
    draft_text = read_draft_text(args.draft)
    document = parse_document(draft_text, model_name=args.spacy_model)
    report = extract_features(document)

    if args.json:
        print(json.dumps(feature_report_to_dict(report), indent=2))
    else:
        print(format_feature_report(report))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``tagmeme`` CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "fit":
            return run_fit_command(args)
        if args.command == "score":
            return run_score_command(args)
        if args.command == "inspect":
            return run_inspect_command(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"tagmeme error: {exc}", file=sys.stderr)
        return 2

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
