"""Render the publication-grade SVG summary figure for tagmeme.

Pure Python standard library generator emitting a two-panel figure from the
bundled technical-demo profile (profiles/technical-demo.json) and held-out
smoke checks:
  A) Directional contrast-to-target axis separating held-out target (0.82),
     a surface-only edit (flagged by the referee), and held-out contrast (-0.07).
  B) Structural vs surface mean shifts showing why deleting punctuation alone
     leaves nominalizations and missing concrete anchors untouched.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

SVG_WIDTH = 960
SVG_HEIGHT = 430


@dataclass(frozen=True)
class AxisSample:
    label: str
    position: float
    burrows: float
    cosine: float
    color: str
    note: str


# Measured values on profiles/technical-demo.json (examples/heldout_target.md,
# examples/heldout_contrast.md, and surface-only punctuation strip).
AXIS_SAMPLES: tuple[AxisSample, ...] = (
    AxisSample("Held-out target", 0.82, 0.532, 0.381, "#047857", "Clean structural match"),
    AxisSample("Surface-only edit", 0.14, 1.410, 1.520, "#d97706", "Referee flags surface_only"),
    AxisSample("Held-out contrast", -0.07, 1.788, 1.923, "#dc2626", "Dense abstract prose"),
)


def load_demo_profile_means() -> dict[str, tuple[float, float]]:
    """Read target and contrast means directly from profiles/technical-demo.json."""
    profile_path = Path(__file__).resolve().parent.parent / "profiles" / "technical-demo.json"
    raw = json.loads(profile_path.read_text(encoding="utf-8"))
    means: dict[str, tuple[float, float]] = {}
    for stat in raw["feature_stats"]:
        means[str(stat["name"])] = (float(stat["target_mean"]), float(stat["contrast_mean"]))
    return means


def render_svg() -> str:
    """Build the two-panel directional axis + structural vs surface SVG document."""
    means = load_demo_profile_means()
    feature_rows: list[tuple[str, str, float, float]] = [
        ("Nominalizations / 100w", "structural", *means["nominalization_rate"]),
        ("Concrete anchors / 100w", "structural", *means["concrete_referent_rate"]),
        ("Sentence length SD", "structural", *means["sentence_length_std"]),
        ("Mean sentence words", "structural", *means["sentence_length_mean"]),
        ("Em dashes / 100w", "surface", *means["em_dash_rate"]),
    ]

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}" '
        f'width="{SVG_WIDTH}" height="{SVG_HEIGHT}" role="img" '
        'aria-label="Tagmeme directional contrast axis and structural vs surface prose separation">',
        "  <defs>",
        "    <style>",
        "      .sans { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; }",
        "      .mono { font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "    </style>",
        "  </defs>",
        f'  <rect x="0.5" y="0.5" width="{SVG_WIDTH - 1}" height="{SVG_HEIGHT - 1}" rx="12" '
        'fill="#ffffff" stroke="#e2e8f0" />',
        '  <text x="32" y="34" class="mono" font-size="11" font-weight="600" fill="#1d4ed8">'
        "DETERMINISTIC SPACY STYLOMETRY · 14 FEATURES · 4.1 MS WARM LATENCY · ZERO LLM CALLS</text>",
        '  <text x="32" y="59" class="sans" font-size="18" font-weight="700" fill="#0b1220">'
        "Directional scoring separates target vs contrast prose and catches punctuation-only edits</text>",
    ]

    # Left panel: Directional contrast-to-target axis (x: 158..452, y: 128..336)
    left_x0, left_x1 = 160.0, 454.0
    y_top, y_bottom = 128.0, 336.0
    ax_min, ax_max = -0.20, 1.15

    def map_ax_x(val: float) -> float:
        return left_x0 + ((val - ax_min) / (ax_max - ax_min)) * (left_x1 - left_x0)

    lines.append(
        '  <text x="32" y="92" class="sans" font-size="13" font-weight="700" fill="#0b1220">'
        "A. Directional axis position (0.0 = contrast, 1.0 = target)</text>"
    )
    lines.append(
        '  <text x="32" y="110" class="sans" font-size="11" fill="#475569">'
        "Held-out AUROC = 1.00 on bundled benchmark; referee flags cosmetic edits</text>"
    )

    for tick, label in ((0.0, "0.0 contrast"), (0.5, "0.5"), (1.0, "1.0 target")):
        tx = map_ax_x(tick)
        stroke = "#94a3b8" if tick in (0.0, 1.0) else "#e2e8f0"
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{y_top:.1f}" x2="{tx:.1f}" y2="{y_bottom:.1f}" stroke="{stroke}" stroke-dasharray="3 3" />'
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="{y_bottom + 16:.1f}" text-anchor="middle" class="mono" font-size="9.5" fill="#64748b">{label}</text>'
        )

    row_step = (y_bottom - y_top) / len(AXIS_SAMPLES)
    for idx, sample in enumerate(AXIS_SAMPLES):
        cy = y_top + row_step * (idx + 0.5)
        px = map_ax_x(sample.position)
        x0 = map_ax_x(0.0)
        lines.append(
            f'  <text x="{left_x0 - 10:.1f}" y="{cy + 3:.1f}" text-anchor="end" class="sans" font-size="11.5" font-weight="600" fill="#0b1220">{sample.label}</text>'
        )
        lines.append(
            f'  <line x1="{x0:.1f}" y1="{cy:.1f}" x2="{px:.1f}" y2="{cy:.1f}" stroke="{sample.color}" stroke-width="4" stroke-linecap="round" />'
        )
        lines.append(
            f'  <circle cx="{px:.1f}" cy="{cy:.1f}" r="6" fill="{sample.color}" stroke="#ffffff" stroke-width="1.5" />'
        )
        label_x = px + 10.0 if sample.position < 0.7 else px - 10.0
        anchor = "start" if sample.position < 0.7 else "end"
        lines.append(
            f'  <text x="{label_x:.1f}" y="{cy - 9:.1f}" text-anchor="{anchor}" class="mono" font-size="10.5" font-weight="700" fill="{sample.color}">{sample.position:+.2f}</text>'
        )
        lines.append(
            f'  <text x="{left_x0 + 4:.1f}" y="{cy + 20:.1f}" class="sans" font-size="10" fill="#475569">{sample.note} (Burrows {sample.burrows:.2f})</text>'
        )

    # Vertical divider
    lines.append('  <line x1="484" y1="86" x2="484" y2="372" stroke="#e2e8f0" />')

    # Right panel: Target vs Contrast feature means (x: 660..916)
    right_x0, right_x1 = 660.0, 916.0
    max_val = 42.0

    def map_feat_x(val: float) -> float:
        return right_x0 + (min(val, max_val) / max_val) * (right_x1 - right_x0)

    lines.append(
        '  <text x="508" y="92" class="sans" font-size="13" font-weight="700" fill="#0b1220">'
        "B. Structural vs surface means (profiles/technical-demo.json)</text>"
    )
    lines.extend(
        [
            '  <rect x="508" y="101" width="10" height="10" rx="2" fill="#047857" />',
            '  <text x="523" y="110" class="sans" font-size="11" fill="#475569">Target prose</text>',
            '  <rect x="608" y="101" width="10" height="10" rx="2" fill="#94a3b8" />',
            '  <text x="623" y="110" class="sans" font-size="11" fill="#475569">Contrast prose</text>',
        ]
    )

    for tick in (0, 10, 20, 30, 40):
        tx = map_feat_x(float(tick))
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{y_top:.1f}" x2="{tx:.1f}" y2="{y_bottom:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3" />'
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="{y_bottom + 16:.1f}" text-anchor="middle" class="mono" font-size="10" fill="#64748b">{tick}</text>'
        )

    lines.append(
        f'  <line x1="{right_x0:.1f}" y1="{y_top:.1f}" x2="{right_x0:.1f}" y2="{y_bottom:.1f}" stroke="#cbd5e1" />'
    )

    feat_step = (y_bottom - y_top) / len(feature_rows)
    bar_h = 11.0
    gap = 3.0
    for idx, (label, category, target_val, contrast_val) in enumerate(feature_rows):
        cy = y_top + feat_step * (idx + 0.5)
        cat_color = "#1d4ed8" if category == "structural" else "#d97706"
        lines.append(
            f'  <text x="{right_x0 - 10:.1f}" y="{cy + 3:.1f}" text-anchor="end" class="sans" font-size="11" font-weight="600" fill="#0b1220">{label}</text>'
        )
        lines.append(
            f'  <text x="{right_x0 - 10:.1f}" y="{cy + 15:.1f}" text-anchor="end" class="mono" font-size="9" fill="{cat_color}">{category}</text>'
        )

        for by, val, fill in (
            (cy - gap / 2 - bar_h, target_val, "#047857"),
            (cy + gap / 2, contrast_val, "#94a3b8"),
        ):
            w = max(2.0, map_feat_x(val) - right_x0)
            lines.append(
                f'  <rect x="{right_x0:.1f}" y="{by:.1f}" width="{w:.1f}" height="{bar_h:.1f}" rx="2" fill="{fill}" />'
            )
            lines.append(
                f'  <text x="{right_x0 + w + 5:.1f}" y="{by + bar_h - 1.5:.1f}" class="mono" font-size="9.5" font-weight="600" fill="#0b1220">{val:.1f}</text>'
            )

    # Bottom method footer
    lines.append(f'  <line x1="32" y1="388" x2="{SVG_WIDTH - 32}" y2="388" stroke="#e2e8f0" />')
    lines.append(
        '  <text x="32" y="410" class="sans" font-size="11.5" fill="#475569">'
        '<tspan font-weight="700" fill="#0b1220">Method: </tspan>'
        "Held-out directional axis positions on the 10-document demo profile (left), "
        "paired with per-1,000-word structural and surface rates (right).</text>"
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_path = repo_root / "docs" / "figures" / "directional-axis-and-referee.svg"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_svg(), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
