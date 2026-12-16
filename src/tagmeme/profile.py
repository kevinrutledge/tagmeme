"""Stylometric voice profile fitting and JSON serialization."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from tagmeme.features import FEATURE_NAMES, FEATURE_SPECS, extract_features
from tagmeme.ir import DEFAULT_SPACY_MODEL, parse_document

__all__ = [
    "DEFAULT_KNN_K",
    "MIN_CORPUS_DOCUMENTS",
    "PROFILE_SCHEMA_VERSION",
    "FeatureStats",
    "VoiceProfile",
    "fit_profile",
    "fit_profile_from_vectors",
    "load_profile",
    "save_profile",
]

# Schema version persisted in profile JSON files so future migrations fail cleanly.
PROFILE_SCHEMA_VERSION = 1

# Minimum documents required per corpus to estimate within-group variance reliably.
MIN_CORPUS_DOCUMENTS = 3

# Default neighborhood size for leave-one-out k-NN rarity checks on the target corpus.
DEFAULT_KNN_K = 3

# Floor below which a feature is treated as constant to prevent division by zero.
MIN_STD_FLOOR = 1e-9


@dataclass(frozen=True)
class FeatureStats:
    """Per-feature summary statistics comparing target and contrast corpora.

    Attributes:
        name: Registered feature identifier.
        category: Feature group (``"structural"`` or ``"surface"``).
        pooled_mean: Mean across all target and contrast documents combined.
        pooled_std: Sample standard deviation across all documents combined.
        target_mean: Mean across target documents.
        target_std: Sample standard deviation across target documents.
        contrast_mean: Mean across contrast documents.
        contrast_std: Sample standard deviation across contrast documents.
        cohens_d: Standardized effect size ``(target_mean - contrast_mean) / s_within``.
        p_value: Two-sided Welch t-test p-value for target vs. contrast separation.
        axis_weight: Component of this feature along the unit directional contrast axis.
    """

    name: str
    category: str
    pooled_mean: float
    pooled_std: float
    target_mean: float
    target_std: float
    contrast_mean: float
    contrast_std: float
    cohens_d: float
    p_value: float
    axis_weight: float


@dataclass(frozen=True)
class VoiceProfile:
    """Serialized summary statistics separating a target voice from a contrast corpus.

    Stores only numerical feature statistics and standardized target vectors so profile
    files never retain raw prose or private source documents.
    """

    name: str
    schema_version: int
    spacy_model: str
    feature_names: tuple[str, ...]
    target_doc_count: int
    contrast_doc_count: int
    feature_stats: tuple[FeatureStats, ...]
    target_centroid_z: tuple[float, ...]
    contrast_centroid_z: tuple[float, ...]
    directional_axis: tuple[float, ...]
    target_vectors_z: tuple[tuple[float, ...], ...]
    target_knn_distances: tuple[float, ...]
    knn_k: int


def compute_cohens_d(
    target_col: NDArray[np.float64],
    contrast_col: NDArray[np.float64],
) -> float:
    """Compute pooled within-group Cohen's d (positive when target exceeds contrast)."""
    n_target = len(target_col)
    n_contrast = len(contrast_col)
    target_var = float(np.var(target_col, ddof=1))
    contrast_var = float(np.var(contrast_col, ddof=1))

    degrees_of_freedom = (n_target - 1) + (n_contrast - 1)
    pooled_within_var = ((n_target - 1) * target_var + (n_contrast - 1) * contrast_var) / degrees_of_freedom
    pooled_within_std = math.sqrt(max(0.0, pooled_within_var))
    if pooled_within_std < MIN_STD_FLOOR:
        return 0.0

    mean_diff = float(np.mean(target_col)) - float(np.mean(contrast_col))
    return mean_diff / pooled_within_std


def compute_welch_p_value(
    target_col: NDArray[np.float64],
    contrast_col: NDArray[np.float64],
) -> float:
    """Compute two-sided Welch t-test p-value using the Welch-Satterthwaite formula."""
    n_target = len(target_col)
    n_contrast = len(contrast_col)
    mean_diff = float(np.mean(target_col)) - float(np.mean(contrast_col))

    target_std = float(np.std(target_col, ddof=1))
    contrast_std = float(np.std(contrast_col, ddof=1))
    # Clamp near-zero sample variance to 0.0 to avoid floating-point cancellation noise.
    target_var = 0.0 if target_std < MIN_STD_FLOOR else target_std * target_std
    contrast_var = 0.0 if contrast_std < MIN_STD_FLOOR else contrast_std * contrast_std

    se_target = target_var / float(n_target)
    se_contrast = contrast_var / float(n_contrast)
    se_total = se_target + se_contrast
    if se_total < MIN_STD_FLOOR:
        return 1.0 if abs(mean_diff) < MIN_STD_FLOOR else 0.0

    t_stat = abs(mean_diff) / math.sqrt(se_total)
    df_denom = (se_target * se_target) / float(n_target - 1) + (se_contrast * se_contrast) / float(
        n_contrast - 1
    )
    degrees_of_freedom = (se_total * se_total) / df_denom
    p_value = float(2.0 * stats.t.sf(t_stat, degrees_of_freedom))
    if math.isnan(p_value):
        return 1.0
    return p_value


def standardize_matrix(
    matrix: NDArray[np.float64],
    pooled_means: NDArray[np.float64],
    pooled_stds: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Convert raw feature rows to z-scores using pooled mean and standard deviation."""
    standardized = np.zeros_like(matrix, dtype=np.float64)

    for column_index in range(matrix.shape[1]):
        column_std = float(pooled_stds[column_index])
        if column_std < MIN_STD_FLOOR:
            continue
        standardized[:, column_index] = (matrix[:, column_index] - pooled_means[column_index]) / column_std

    return standardized


def compute_leave_one_out_knn(target_z: NDArray[np.float64], knn_k: int) -> tuple[float, ...]:
    """Compute sorted leave-one-out k-NN Euclidean distances among target vectors."""
    doc_count = target_z.shape[0]
    distances: list[float] = []

    for row_index in range(doc_count):
        diffs = target_z - target_z[row_index]
        all_dists = np.linalg.norm(diffs, axis=1)
        other_dists = np.delete(all_dists, row_index)
        nearest = np.sort(other_dists)[:knn_k]
        distances.append(float(np.mean(nearest)))

    distances.sort()
    return tuple(distances)


def validate_vector_matrix(
    vectors: Sequence[Sequence[float]],
    label: str,
    expected_width: int,
) -> NDArray[np.float64]:
    """Validate corpus size and feature width, returning a 2D float64 array."""
    if len(vectors) < MIN_CORPUS_DOCUMENTS:
        message = (
            f"{label} corpus requires at least {MIN_CORPUS_DOCUMENTS} documents, received {len(vectors)}."
        )
        raise ValueError(message)

    for row_index, row in enumerate(vectors):
        if len(row) != expected_width:
            message = f"{label} document {row_index} has {len(row)} features; expected {expected_width}."
            raise ValueError(message)

    return np.asarray(vectors, dtype=np.float64)


def fit_profile_from_vectors(
    name: str,
    target_vectors: Sequence[Sequence[float]],
    contrast_vectors: Sequence[Sequence[float]],
    spacy_model: str = DEFAULT_SPACY_MODEL,
) -> VoiceProfile:
    """Fit a ``VoiceProfile`` directly from extracted feature vectors.

    Args:
        name: Human-readable profile name.
        target_vectors: Feature vectors from the target writing corpus.
        contrast_vectors: Feature vectors from the contrast writing corpus.
        spacy_model: Name of the spaCy pipeline that produced the vectors.

    Returns:
        Fitted ``VoiceProfile`` with pooled z-score parameters, effect sizes,
        unit directional axis, and k-NN reference distances.

    Raises:
        ValueError: If either corpus has fewer than ``MIN_CORPUS_DOCUMENTS`` items
            or any vector has the wrong width.
    """
    if not name.strip():
        raise ValueError("Profile name must be non-empty.")

    feature_width = len(FEATURE_NAMES)
    target_matrix = validate_vector_matrix(target_vectors, "Target", feature_width)
    contrast_matrix = validate_vector_matrix(contrast_vectors, "Contrast", feature_width)

    combined = np.vstack([target_matrix, contrast_matrix])
    pooled_means = np.mean(combined, axis=0)
    pooled_stds = np.std(combined, axis=0, ddof=1)

    target_z = standardize_matrix(target_matrix, pooled_means, pooled_stds)
    contrast_z = standardize_matrix(contrast_matrix, pooled_means, pooled_stds)

    target_centroid = np.mean(target_z, axis=0)
    contrast_centroid = np.mean(contrast_z, axis=0)

    raw_axis = target_centroid - contrast_centroid
    axis_norm = float(np.linalg.norm(raw_axis))
    if axis_norm < MIN_STD_FLOOR:
        unit_axis = np.zeros(feature_width, dtype=np.float64)
    else:
        unit_axis = raw_axis / axis_norm

    feature_stats_list: list[FeatureStats] = []
    for index, spec in enumerate(FEATURE_SPECS):
        target_col = target_matrix[:, index]
        contrast_col = contrast_matrix[:, index]
        feature_stats_list.append(
            FeatureStats(
                name=spec.name,
                category=spec.category,
                pooled_mean=float(pooled_means[index]),
                pooled_std=float(pooled_stds[index]),
                target_mean=float(np.mean(target_col)),
                target_std=float(np.std(target_col, ddof=1)),
                contrast_mean=float(np.mean(contrast_col)),
                contrast_std=float(np.std(contrast_col, ddof=1)),
                cohens_d=compute_cohens_d(target_col, contrast_col),
                p_value=compute_welch_p_value(target_col, contrast_col),
                axis_weight=float(unit_axis[index]),
            )
        )

    knn_k = min(DEFAULT_KNN_K, max(1, target_matrix.shape[0] - 1))
    knn_distances = compute_leave_one_out_knn(target_z, knn_k)
    target_vectors_z_tuple = tuple(tuple(float(value) for value in row) for row in target_z)

    return VoiceProfile(
        name=name.strip(),
        schema_version=PROFILE_SCHEMA_VERSION,
        spacy_model=spacy_model,
        feature_names=FEATURE_NAMES,
        target_doc_count=int(target_matrix.shape[0]),
        contrast_doc_count=int(contrast_matrix.shape[0]),
        feature_stats=tuple(feature_stats_list),
        target_centroid_z=tuple(float(value) for value in target_centroid),
        contrast_centroid_z=tuple(float(value) for value in contrast_centroid),
        directional_axis=tuple(float(value) for value in unit_axis),
        target_vectors_z=target_vectors_z_tuple,
        target_knn_distances=knn_distances,
        knn_k=knn_k,
    )


def fit_profile(
    name: str,
    target_texts: Sequence[str],
    contrast_texts: Sequence[str],
    model_name: str = DEFAULT_SPACY_MODEL,
) -> VoiceProfile:
    """Parse raw target and contrast documents and fit a ``VoiceProfile``.

    Args:
        name: Human-readable profile name.
        target_texts: Raw prose strings representing the target voice.
        contrast_texts: Raw prose strings representing the contrast style.
        model_name: Installed spaCy pipeline name.

    Returns:
        Fitted ``VoiceProfile`` ready for scoring and JSON persistence.
    """
    target_vectors = [extract_features(parse_document(text, model_name)).vector for text in target_texts]
    contrast_vectors = [extract_features(parse_document(text, model_name)).vector for text in contrast_texts]
    return fit_profile_from_vectors(
        name=name,
        target_vectors=target_vectors,
        contrast_vectors=contrast_vectors,
        spacy_model=model_name,
    )


def profile_to_dict(profile: VoiceProfile) -> dict[str, Any]:
    """Serialize a ``VoiceProfile`` into a JSON-compatible dictionary."""
    return {
        "name": profile.name,
        "schema_version": profile.schema_version,
        "spacy_model": profile.spacy_model,
        "feature_names": list(profile.feature_names),
        "target_doc_count": profile.target_doc_count,
        "contrast_doc_count": profile.contrast_doc_count,
        "feature_stats": [
            {
                "name": stat.name,
                "category": stat.category,
                "pooled_mean": stat.pooled_mean,
                "pooled_std": stat.pooled_std,
                "target_mean": stat.target_mean,
                "target_std": stat.target_std,
                "contrast_mean": stat.contrast_mean,
                "contrast_std": stat.contrast_std,
                "cohens_d": stat.cohens_d,
                "p_value": stat.p_value,
                "axis_weight": stat.axis_weight,
            }
            for stat in profile.feature_stats
        ],
        "target_centroid_z": list(profile.target_centroid_z),
        "contrast_centroid_z": list(profile.contrast_centroid_z),
        "directional_axis": list(profile.directional_axis),
        "target_vectors_z": [list(row) for row in profile.target_vectors_z],
        "target_knn_distances": list(profile.target_knn_distances),
        "knn_k": profile.knn_k,
    }


def profile_from_dict(payload: dict[str, Any]) -> VoiceProfile:
    """Validate and reconstruct a ``VoiceProfile`` from a parsed JSON dictionary."""
    schema_version = int(payload["schema_version"])
    if schema_version != PROFILE_SCHEMA_VERSION:
        message = f"Unsupported profile schema_version {schema_version}; expected {PROFILE_SCHEMA_VERSION}."
        raise ValueError(message)

    feature_names = tuple(str(item) for item in payload["feature_names"])
    if feature_names != FEATURE_NAMES:
        raise ValueError("Profile feature_names do not match the installed tagmeme feature registry.")

    stats_tuple = tuple(
        FeatureStats(
            name=str(item["name"]),
            category=str(item["category"]),
            pooled_mean=float(item["pooled_mean"]),
            pooled_std=float(item["pooled_std"]),
            target_mean=float(item["target_mean"]),
            target_std=float(item["target_std"]),
            contrast_mean=float(item["contrast_mean"]),
            contrast_std=float(item["contrast_std"]),
            cohens_d=float(item["cohens_d"]),
            p_value=float(item["p_value"]),
            axis_weight=float(item["axis_weight"]),
        )
        for item in payload["feature_stats"]
    )

    return VoiceProfile(
        name=str(payload["name"]),
        schema_version=schema_version,
        spacy_model=str(payload["spacy_model"]),
        feature_names=feature_names,
        target_doc_count=int(payload["target_doc_count"]),
        contrast_doc_count=int(payload["contrast_doc_count"]),
        feature_stats=stats_tuple,
        target_centroid_z=tuple(float(v) for v in payload["target_centroid_z"]),
        contrast_centroid_z=tuple(float(v) for v in payload["contrast_centroid_z"]),
        directional_axis=tuple(float(v) for v in payload["directional_axis"]),
        target_vectors_z=tuple(tuple(float(v) for v in row) for row in payload["target_vectors_z"]),
        target_knn_distances=tuple(float(v) for v in payload["target_knn_distances"]),
        knn_k=int(payload["knn_k"]),
    )


def save_profile(profile: VoiceProfile, path: Path) -> None:
    """Write a ``VoiceProfile`` as formatted JSON to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(profile_to_dict(profile), indent=2, sort_keys=False)
    path.write_text(serialized + "\n", encoding="utf-8")


def load_profile(path: Path) -> VoiceProfile:
    """Read and validate a ``VoiceProfile`` JSON file from ``path``."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Profile file '{path}' must contain a JSON object.")
    return profile_from_dict(payload)
