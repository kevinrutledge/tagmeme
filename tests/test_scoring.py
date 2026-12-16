"""Unit tests for directional scoring, foregrounding, referee warnings, and held-out AUROC."""

from __future__ import annotations

from tagmeme.features import FEATURE_NAMES, FeatureReport, extract_features
from tagmeme.ir import parse_document
from tagmeme.profile import VoiceProfile, fit_profile_from_vectors
from tagmeme.scoring import (
    compute_auroc,
    raw_euclidean_distance,
    score_feature_report,
    score_text,
)


def test_held_out_documents_achieve_high_auroc_and_beat_raw_euclidean(
    fitted_profile: VoiceProfile,
    target_corpus: tuple[str, ...],
    contrast_corpus: tuple[str, ...],
) -> None:
    held_out_targets = target_corpus[5:]
    held_out_contrasts = contrast_corpus[5:]

    target_axis = [score_text(doc, fitted_profile).axis_projection for doc in held_out_targets]
    contrast_axis = [score_text(doc, fitted_profile).axis_projection for doc in held_out_contrasts]
    directional_auroc = compute_auroc(target_axis, contrast_axis)

    target_mean = [stat.target_mean for stat in fitted_profile.feature_stats]
    target_neg_euclid = [
        -raw_euclidean_distance(extract_features(parse_document(doc)).vector, target_mean)
        for doc in held_out_targets
    ]
    contrast_neg_euclid = [
        -raw_euclidean_distance(extract_features(parse_document(doc)).vector, target_mean)
        for doc in held_out_contrasts
    ]
    baseline_auroc = compute_auroc(target_neg_euclid, contrast_neg_euclid)

    assert directional_auroc >= 0.90
    assert directional_auroc >= baseline_auroc
    assert min(target_axis) > max(contrast_axis)


def test_foregrounding_suppresses_noise_and_toward_target_features() -> None:
    # Feature 0: target >> contrast (d > 0). Feature 1: target << contrast (d < 0).
    # Remaining features: identical distributions (noise, |d| ~ 0).
    target_rows: list[list[float]] = []
    contrast_rows: list[list[float]] = []
    for offset in (-0.2, -0.1, 0.0, 0.1, 0.2):
        target_row = [10.0 + offset, 2.0 + offset] + [5.0 + offset for _ in range(len(FEATURE_NAMES) - 2)]
        contrast_row = [2.0 + offset, 10.0 + offset] + [5.0 + offset for _ in range(len(FEATURE_NAMES) - 2)]
        target_rows.append(target_row)
        contrast_rows.append(contrast_row)

    profile = fit_profile_from_vectors("foreground-test", target_rows, contrast_rows)

    # Draft moves further toward target on feature 0 (12.0 > 10.0), moves away on feature 1 (8.0 > 2.0),
    # and spikes on noise feature 2 (50.0). Only feature 1 should be foregrounded.
    draft_vector = (12.0, 8.0, 50.0, *(5.0 for _ in range(len(FEATURE_NAMES) - 3)))
    draft_values = dict(zip(FEATURE_NAMES, draft_vector, strict=True))
    draft_locations: dict[str, tuple[int, ...]] = dict.fromkeys(FEATURE_NAMES, (1,))
    draft_report = FeatureReport(
        word_count=100,
        sentence_count=6,
        paragraph_count=2,
        values=draft_values,
        locations=draft_locations,
        vector=draft_vector,
    )

    scored = score_feature_report(draft_report, profile)
    flagged_names = [item.name for item in scored.deviations]

    assert flagged_names == [FEATURE_NAMES[1]]
    assert scored.deviations[0].direction == "too_high"


def test_referee_flags_variance_collapse_and_over_correction(fitted_profile: VoiceProfile) -> None:
    uniform_draft = (
        "The worker reads one queue item now. "
        "The worker writes one clean log line. "
        "The worker sends one short reply back. "
        "The worker closes one open socket fast. "
        "The worker checks one local timer next."
    )
    uniform_score = score_text(uniform_draft, fitted_profile)
    uniform_codes = {warning.code for warning in uniform_score.warnings}
    assert "variance_collapsed" in uniform_codes

    # Extreme overshoot on separating target features triggers over_corrected.
    overshoot_values = {stat.name: stat.target_mean for stat in fitted_profile.feature_stats}
    for stat in fitted_profile.feature_stats:
        if abs(stat.cohens_d) >= 0.5:
            sign = 1.0 if stat.cohens_d > 0.0 else -1.0
            overshoot_values[stat.name] = stat.target_mean + sign * stat.pooled_std * 4.0

    overshoot_report = FeatureReport(
        word_count=120,
        sentence_count=6,
        paragraph_count=2,
        values=overshoot_values,
        locations=dict.fromkeys(FEATURE_NAMES, (1,)),
        vector=tuple(overshoot_values[name] for name in FEATURE_NAMES),
    )
    overshoot_score = score_feature_report(overshoot_report, fitted_profile)
    overshoot_codes = {warning.code for warning in overshoot_score.warnings}
    assert "over_corrected" in overshoot_codes


def test_referee_flags_surface_only_and_insufficient_change(
    fitted_profile: VoiceProfile,
    contrast_corpus: tuple[str, ...],
) -> None:
    contrast_draft = contrast_corpus[5]

    # Unchanged revision should flag insufficient_change.
    same_score = score_text(contrast_draft, fitted_profile, prior_text=contrast_draft)
    same_codes = {warning.code for warning in same_score.warnings}
    assert "insufficient_change" in same_codes

    # Strip surface punctuation only while leaving nominalizations and uniform sentence cadence intact.
    prior_report = extract_features(parse_document(contrast_draft))
    edited_values = dict(prior_report.values)
    edited_values["em_dash_rate"] = 0.0
    edited_values["semicolon_rate"] = 0.0
    edited_values["colon_rate"] = 0.0
    edited_values["expletive_opener_rate"] = 0.0
    edited_values["trailing_which_rate"] = 0.0

    edited_report = FeatureReport(
        word_count=prior_report.word_count,
        sentence_count=prior_report.sentence_count,
        paragraph_count=prior_report.paragraph_count,
        values=edited_values,
        locations=prior_report.locations,
        vector=tuple(edited_values[name] for name in FEATURE_NAMES),
    )

    surface_only_score = score_feature_report(edited_report, fitted_profile, prior_report=prior_report)
    surface_only_codes = {warning.code for warning in surface_only_score.warnings}
    assert "surface_only" in surface_only_codes
