"""Deterministic stylometric prose diagnostics and directional contrast scoring."""

from __future__ import annotations

from tagmeme.features import FEATURE_NAMES, FEATURE_SPECS, FeatureReport, FeatureSpec, extract_features
from tagmeme.ir import DocumentIR, ParagraphNode, SentenceNode, TokenSpan, parse_document, strip_non_prose
from tagmeme.profile import (
    FeatureStats,
    VoiceProfile,
    fit_profile,
    fit_profile_from_vectors,
    load_profile,
    save_profile,
)
from tagmeme.scoring import (
    FeatureDeviation,
    RefereeWarning,
    ScoreReport,
    compute_auroc,
    raw_euclidean_distance,
    score_document,
    score_feature_report,
    score_text,
)

__all__ = [
    "__version__",
    "FEATURE_NAMES",
    "FEATURE_SPECS",
    "DocumentIR",
    "FeatureDeviation",
    "FeatureReport",
    "FeatureSpec",
    "FeatureStats",
    "ParagraphNode",
    "RefereeWarning",
    "ScoreReport",
    "SentenceNode",
    "TokenSpan",
    "VoiceProfile",
    "compute_auroc",
    "extract_features",
    "fit_profile",
    "fit_profile_from_vectors",
    "load_profile",
    "parse_document",
    "raw_euclidean_distance",
    "save_profile",
    "score_document",
    "score_feature_report",
    "score_text",
    "strip_non_prose",
]

__version__ = "0.1.0"
