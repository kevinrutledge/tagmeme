"""Directional stylometric scoring, foregrounding, and anti-gaming referee."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from tagmeme.features import FeatureReport, extract_features
from tagmeme.ir import DocumentIR, parse_document
from tagmeme.profile import FeatureStats, VoiceProfile

__all__ = [
    "DEFAULT_EFFECT_THRESHOLD",
    "FeatureDeviation",
    "RefereeWarning",
    "ScoreReport",
    "compute_auroc",
    "raw_euclidean_distance",
    "score_document",
    "score_feature_report",
    "score_text",
]

# Minimum |Cohen's d| required before a feature is treated as separating target from contrast.
DEFAULT_EFFECT_THRESHOLD = 0.5

# Minimum z-score movement toward contrast required before reporting a feature deviation.
MIN_AWAY_Z_THRESHOLD = 0.5

# Floor guarding denominators in z-score standardization and cosine similarity.
ZERO_FLOOR = 1e-9

# Sentence count below which variance-collapse checks are too noisy to trigger.
MIN_SENTENCES_FOR_VARIANCE_CHECK = 4

# Ratio of draft-to-target sentence length std below which rhythm is flagged as collapsed.
VARIANCE_COLLAPSE_RATIO = 0.45

# Thresholds detecting drafts artificially ironed onto the target centroid mean.
FLATTENED_BURROWS_THRESHOLD = 0.35
FLATTENED_FEATURE_BAND_Z = 0.35
FLATTENED_FEATURE_SHARE = 0.80

# Thresholds detecting drafts that overshoot the target voice along separating dimensions.
OVER_CORRECTION_AXIS_LIMIT = 1.75
OVER_CORRECTION_FEATURE_Z = 2.50

# Thresholds detecting cosmetic surface-only edits or negligible revisions against a prior draft.
SURFACE_IMPROVEMENT_MIN = 0.25
STRUCTURAL_IMPROVEMENT_MIN = 0.10
INSUFFICIENT_CHANGE_L2 = 0.20


@dataclass(frozen=True)
class FeatureDeviation:
    """One foregrounded feature moving away from the target voice toward the contrast corpus.

    Attributes:
        name: Registered feature identifier.
        category: Feature group (``"structural"`` or ``"surface"``).
        draft_value: Measured scalar value in the draft.
        target_mean: Target corpus mean for this feature.
        contrast_mean: Contrast corpus mean for this feature.
        z_score: Draft value standardized with the profile's pooled mean and std.
        cohens_d: Signed effect size (positive when target exceeds contrast).
        away_magnitude: Priority score ``|delta_z| * |cohens_d|`` along the away direction.
        direction: Either ``"too_high"`` or ``"too_low"`` relative to the target centroid.
        locations: One-based sentence indices in the draft linked to this feature.
    """

    name: str
    category: str
    draft_value: float
    target_mean: float
    contrast_mean: float
    z_score: float
    cohens_d: float
    away_magnitude: float
    direction: str
    locations: tuple[int, ...]


@dataclass(frozen=True)
class RefereeWarning:
    """Deterministic diagnostic flagging degenerate revisions or metric gaming."""

    code: str
    severity: str
    message: str
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class ScoreReport:
    """Complete stylometric diagnostic report for one draft against a ``VoiceProfile``."""

    profile_name: str
    word_count: int
    sentence_count: int
    paragraph_count: int
    burrows_delta: float
    cosine_delta: float
    axis_projection: float
    axis_position: float
    rarity_percentile: float
    deviations: tuple[FeatureDeviation, ...]
    warnings: tuple[RefereeWarning, ...]
    feature_values: dict[str, float]


def standardize_vector(vector: Sequence[float], profile: VoiceProfile) -> NDArray[np.float64]:
    """Standardize a raw feature vector using the profile's pooled mean and std."""
    standardized = np.zeros(len(profile.feature_stats), dtype=np.float64)

    for index, stat in enumerate(profile.feature_stats):
        if stat.pooled_std < ZERO_FLOOR:
            continue
        standardized[index] = (float(vector[index]) - stat.pooled_mean) / stat.pooled_std

    return standardized


def compute_burrows_delta(draft_z: NDArray[np.float64], target_z: NDArray[np.float64]) -> float:
    """Compute Burrows's Delta (mean absolute z-score difference from target centroid)."""
    return float(np.mean(np.abs(draft_z - target_z)))


def compute_cosine_delta(draft_z: NDArray[np.float64], target_z: NDArray[np.float64]) -> float:
    """Compute Cosine Delta (``1 - cos(draft_z, target_z)``; Evert et al., 2017)."""
    draft_norm = float(np.linalg.norm(draft_z))
    target_norm = float(np.linalg.norm(target_z))
    if draft_norm < ZERO_FLOOR or target_norm < ZERO_FLOOR:
        return 1.0

    similarity = float(np.dot(draft_z, target_z)) / (draft_norm * target_norm)
    clamped = max(-1.0, min(1.0, similarity))
    return 1.0 - clamped


def compute_axis_metrics(
    draft_z: NDArray[np.float64],
    profile: VoiceProfile,
) -> tuple[float, float]:
    """Project ``draft_z`` onto the directional axis and normalize contrast=0, target=1."""
    axis = np.asarray(profile.directional_axis, dtype=np.float64)
    target_centroid = np.asarray(profile.target_centroid_z, dtype=np.float64)
    contrast_centroid = np.asarray(profile.contrast_centroid_z, dtype=np.float64)

    projection = float(np.dot(draft_z, axis))
    target_proj = float(np.dot(target_centroid, axis))
    contrast_proj = float(np.dot(contrast_centroid, axis))
    span = target_proj - contrast_proj
    if abs(span) < ZERO_FLOOR:
        return projection, 0.5

    position = (projection - contrast_proj) / span
    return projection, position


def compute_rarity_percentile(draft_z: NDArray[np.float64], profile: VoiceProfile) -> float:
    """Compute the empirical k-NN rarity percentile (0..100) relative to target documents."""
    if not profile.target_vectors_z or not profile.target_knn_distances:
        return 0.0

    target_matrix = np.asarray(profile.target_vectors_z, dtype=np.float64)
    distances = np.linalg.norm(target_matrix - draft_z, axis=1)
    nearest = np.sort(distances)[: profile.knn_k]
    draft_knn_dist = float(np.mean(nearest))

    closer_or_equal = sum(1 for ref_dist in profile.target_knn_distances if ref_dist <= draft_knn_dist)
    return 100.0 * closer_or_equal / float(len(profile.target_knn_distances))


def compute_away_deviations(
    report: FeatureReport,
    draft_z: NDArray[np.float64],
    profile: VoiceProfile,
    effect_threshold: float,
) -> tuple[FeatureDeviation, ...]:
    """Identify separating features where the draft drifts away from target toward contrast."""
    deviations: list[FeatureDeviation] = []

    for index, stat in enumerate(profile.feature_stats):
        if abs(stat.cohens_d) < effect_threshold:
            continue

        target_z = profile.target_centroid_z[index]
        delta_z = float(draft_z[index]) - target_z

        # Positive Cohen's d means target > contrast, so drifting toward contrast means delta_z < 0.
        if stat.cohens_d > 0.0:
            away_z = -delta_z
            direction = "too_low"
        else:
            away_z = delta_z
            direction = "too_high"

        if away_z < MIN_AWAY_Z_THRESHOLD:
            continue

        away_magnitude = away_z * abs(stat.cohens_d)
        deviations.append(
            FeatureDeviation(
                name=stat.name,
                category=stat.category,
                draft_value=report.values[stat.name],
                target_mean=stat.target_mean,
                contrast_mean=stat.contrast_mean,
                z_score=float(draft_z[index]),
                cohens_d=stat.cohens_d,
                away_magnitude=away_magnitude,
                direction=direction,
                locations=report.locations[stat.name],
            )
        )

    deviations.sort(key=lambda item: item.away_magnitude, reverse=True)
    return tuple(deviations)


def category_away_total(deviations: tuple[FeatureDeviation, ...], category: str) -> float:
    """Sum away_magnitude across all foregrounded deviations in one feature category."""
    return sum(item.away_magnitude for item in deviations if item.category == category)


def find_stat_by_name(profile: VoiceProfile, name: str) -> FeatureStats | None:
    """Return the ``FeatureStats`` entry matching ``name``, or None if absent."""
    for stat in profile.feature_stats:
        if stat.name == name:
            return stat
    return None


def evaluate_referee_warnings(
    report: FeatureReport,
    draft_z: NDArray[np.float64],
    profile: VoiceProfile,
    burrows_delta: float,
    axis_position: float,
    deviations: tuple[FeatureDeviation, ...],
    prior_report: FeatureReport | None,
    effect_threshold: float,
) -> tuple[RefereeWarning, ...]:
    """Run deterministic anti-gaming checks on the draft and optional prior revision."""
    warnings: list[RefereeWarning] = []

    std_stat = find_stat_by_name(profile, "sentence_length_std")
    variance_collapsed = False
    if (
        std_stat is not None
        and report.sentence_count >= MIN_SENTENCES_FOR_VARIANCE_CHECK
        and std_stat.target_mean > ZERO_FLOOR
    ):
        draft_std = report.values["sentence_length_std"]
        ratio = draft_std / std_stat.target_mean
        if ratio < VARIANCE_COLLAPSE_RATIO:
            variance_collapsed = True
            warnings.append(
                RefereeWarning(
                    code="variance_collapsed",
                    severity="warning",
                    message=(
                        "Sentence-length variance collapsed below target rhythm; "
                        "cadence reads mechanically uniform."
                    ),
                    evidence=(
                        f"draft sentence_length_std={draft_std:.2f}",
                        f"target mean={std_stat.target_mean:.2f}",
                    ),
                )
            )

    separating_indices = [
        index for index, stat in enumerate(profile.feature_stats) if abs(stat.cohens_d) >= effect_threshold
    ]
    if separating_indices:
        near_centroid = sum(
            1
            for index in separating_indices
            if abs(float(draft_z[index]) - profile.target_centroid_z[index]) <= FLATTENED_FEATURE_BAND_Z
        )
        near_share = near_centroid / float(len(separating_indices))
        if (
            variance_collapsed
            and burrows_delta < FLATTENED_BURROWS_THRESHOLD
            and near_share >= FLATTENED_FEATURE_SHARE
        ):
            warnings.append(
                RefereeWarning(
                    code="flattened_to_mean",
                    severity="warning",
                    message=(
                        "Draft hugs the target centroid while collapsing sentence variance; "
                        "natural variation appears ironed out."
                    ),
                    evidence=(
                        f"burrows_delta={burrows_delta:.2f}",
                        f"separating features within 0.35 SD={near_centroid}/{len(separating_indices)}",
                    ),
                )
            )

    overshot_features: list[str] = []
    for index in separating_indices:
        stat = profile.feature_stats[index]
        delta_z = float(draft_z[index]) - profile.target_centroid_z[index]
        toward_target_z = delta_z if stat.cohens_d > 0.0 else -delta_z
        if toward_target_z > OVER_CORRECTION_FEATURE_Z:
            overshot_features.append(f"{stat.name} (+{toward_target_z:.2f} SD past target)")

    if axis_position > OVER_CORRECTION_AXIS_LIMIT or overshot_features:
        evidence_items = [f"axis_position={axis_position:.2f}", *overshot_features[:4]]
        warnings.append(
            RefereeWarning(
                code="over_corrected",
                severity="warning",
                message=(
                    "Draft overshoots past the target corpus along separating features; "
                    "revision may be exaggerating target traits."
                ),
                evidence=tuple(evidence_items),
            )
        )

    if prior_report is not None:
        prior_z = standardize_vector(prior_report.vector, profile)
        prior_deviations = compute_away_deviations(prior_report, prior_z, profile, effect_threshold)

        movement_l2 = float(np.linalg.norm(draft_z - prior_z))
        if deviations and movement_l2 < INSUFFICIENT_CHANGE_L2:
            warnings.append(
                RefereeWarning(
                    code="insufficient_change",
                    severity="info",
                    message="Revision moved negligibly in feature space while deviations remain.",
                    evidence=(
                        f"feature_l2_delta={movement_l2:.3f}",
                        f"remaining_deviations={len(deviations)}",
                    ),
                )
            )

        prior_surface = category_away_total(prior_deviations, "surface")
        current_surface = category_away_total(deviations, "surface")
        prior_structural = category_away_total(prior_deviations, "structural")
        current_structural = category_away_total(deviations, "structural")

        prior_surface_count = sum(1 for item in prior_deviations if item.category == "surface")
        current_surface_count = sum(1 for item in deviations if item.category == "surface")
        prior_structural_count = sum(1 for item in prior_deviations if item.category == "structural")
        current_structural_count = sum(1 for item in deviations if item.category == "structural")
        surface_pct = (
            round(100.0 * (current_surface - prior_surface) / prior_surface)
            if prior_surface > ZERO_FLOOR
            else 0
        )
        structural_pct = (
            round(100.0 * (current_structural - prior_structural) / prior_structural)
            if prior_structural > ZERO_FLOOR
            else 0
        )

        surface_drop = prior_surface - current_surface
        structural_drop = prior_structural - current_structural
        if (
            surface_drop >= SURFACE_IMPROVEMENT_MIN
            and structural_drop < STRUCTURAL_IMPROVEMENT_MIN
            and current_structural > 0.0
        ):
            warnings.append(
                RefereeWarning(
                    code="surface_only",
                    severity="warning",
                    message=(
                        "Revision stripped surface markers without resolving underlying "
                        "structural deviations."
                    ),
                    evidence=(
                        f"surface_drift: {surface_pct:+d}% ({prior_surface_count} -> {current_surface_count} flags)",
                        f"structural_drift: {structural_pct:+d}% ({prior_structural_count} -> {current_structural_count} flags)",
                    ),
                )
            )

    return tuple(warnings)


def score_feature_report(
    report: FeatureReport,
    profile: VoiceProfile,
    prior_report: FeatureReport | None = None,
    effect_threshold: float = DEFAULT_EFFECT_THRESHOLD,
) -> ScoreReport:
    """Score an extracted ``FeatureReport`` against a fitted ``VoiceProfile``.

    Args:
        report: Feature extraction output for the draft under review.
        profile: Fitted ``VoiceProfile`` defining target and contrast distributions.
        prior_report: Optional earlier draft features to evaluate revision integrity.
        effect_threshold: Minimum ``|Cohen's d|`` for foregrounding a deviation.

    Returns:
        ``ScoreReport`` containing Delta metrics, directional axis score, rarity
        percentile, ranked away-from-target deviations, and referee warnings.
    """
    draft_z = standardize_vector(report.vector, profile)
    target_centroid = np.asarray(profile.target_centroid_z, dtype=np.float64)

    burrows_delta = compute_burrows_delta(draft_z, target_centroid)
    cosine_delta = compute_cosine_delta(draft_z, target_centroid)
    axis_projection, axis_position = compute_axis_metrics(draft_z, profile)
    rarity_percentile = compute_rarity_percentile(draft_z, profile)
    deviations = compute_away_deviations(report, draft_z, profile, effect_threshold)

    warnings = evaluate_referee_warnings(
        report=report,
        draft_z=draft_z,
        profile=profile,
        burrows_delta=burrows_delta,
        axis_position=axis_position,
        deviations=deviations,
        prior_report=prior_report,
        effect_threshold=effect_threshold,
    )

    return ScoreReport(
        profile_name=profile.name,
        word_count=report.word_count,
        sentence_count=report.sentence_count,
        paragraph_count=report.paragraph_count,
        burrows_delta=burrows_delta,
        cosine_delta=cosine_delta,
        axis_projection=axis_projection,
        axis_position=axis_position,
        rarity_percentile=rarity_percentile,
        deviations=deviations,
        warnings=warnings,
        feature_values=dict(report.values),
    )


def score_document(
    document: DocumentIR,
    profile: VoiceProfile,
    prior_document: DocumentIR | None = None,
    effect_threshold: float = DEFAULT_EFFECT_THRESHOLD,
) -> ScoreReport:
    """Extract features from a ``DocumentIR`` and score it against ``profile``."""
    report = extract_features(document)
    prior_report = extract_features(prior_document) if prior_document is not None else None
    return score_feature_report(
        report=report,
        profile=profile,
        prior_report=prior_report,
        effect_threshold=effect_threshold,
    )


def score_text(
    text: str,
    profile: VoiceProfile,
    prior_text: str | None = None,
    effect_threshold: float = DEFAULT_EFFECT_THRESHOLD,
) -> ScoreReport:
    """Parse raw text and score it against a fitted ``VoiceProfile``.

    Args:
        text: Draft text (plain text or Markdown).
        profile: Fitted ``VoiceProfile`` to score against.
        prior_text: Optional prior revision text to check for surface-only edits.
        effect_threshold: Minimum ``|Cohen's d|`` for foregrounding a deviation.

    Returns:
        Complete ``ScoreReport`` for the draft.
    """
    document = parse_document(text, model_name=profile.spacy_model)
    prior_document = (
        parse_document(prior_text, model_name=profile.spacy_model) if prior_text is not None else None
    )
    return score_document(
        document=document,
        profile=profile,
        prior_document=prior_document,
        effect_threshold=effect_threshold,
    )


def compute_auroc(
    target_scores: Sequence[float],
    contrast_scores: Sequence[float],
) -> float:
    """Compute exact Mann-Whitney AUROC where higher scores indicate the target class.

    Args:
        target_scores: Scores assigned to held-out target documents.
        contrast_scores: Scores assigned to held-out contrast documents.

    Returns:
        Area under the ROC curve in ``[0.0, 1.0]``.

    Raises:
        ValueError: If either score sequence is empty.
    """
    if not target_scores or not contrast_scores:
        raise ValueError("Both target_scores and contrast_scores must be non-empty.")

    wins = 0.0
    for target_score in target_scores:
        for contrast_score in contrast_scores:
            if target_score > contrast_score:
                wins += 1.0
            elif target_score == contrast_score:
                wins += 0.5

    total_pairs = float(len(target_scores) * len(contrast_scores))
    return wins / total_pairs


def raw_euclidean_distance(
    vector: Sequence[float],
    target_mean: Sequence[float],
) -> float:
    """Compute unweighted Euclidean distance on raw feature scales as a simple baseline."""
    if len(vector) != len(target_mean):
        raise ValueError("Vectors must have equal length.")

    squared_sum = sum((float(a) - float(b)) ** 2 for a, b in zip(vector, target_mean, strict=True))
    return math.sqrt(squared_sum)
