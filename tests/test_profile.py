"""Unit tests for stylometric voice profile fitting and serialization."""

from __future__ import annotations

from pathlib import Path

import pytest

from tagmeme.features import FEATURE_NAMES
from tagmeme.profile import (
    MIN_CORPUS_DOCUMENTS,
    VoiceProfile,
    fit_profile,
    fit_profile_from_vectors,
    load_profile,
    save_profile,
)


def make_synthetic_vectors(base: float, count: int) -> list[list[float]]:
    """Build deterministic synthetic feature vectors centered near ``base``."""
    vectors: list[list[float]] = []
    for doc_index in range(count):
        jitter = (doc_index - count / 2.0) * 0.1
        row = [base + jitter if i < 6 else 1.0 + jitter * 0.05 for i in range(len(FEATURE_NAMES))]
        vectors.append(row)
    return vectors


def test_fit_profile_requires_minimum_documents() -> None:
    few_target = make_synthetic_vectors(5.0, MIN_CORPUS_DOCUMENTS - 1)
    enough_contrast = make_synthetic_vectors(1.0, MIN_CORPUS_DOCUMENTS)

    with pytest.raises(ValueError, match="at least"):
        fit_profile_from_vectors("too-small", few_target, enough_contrast)


def test_fit_profile_computes_unit_axis_and_effect_sizes() -> None:
    target = make_synthetic_vectors(8.0, 5)
    contrast = make_synthetic_vectors(2.0, 5)

    profile = fit_profile_from_vectors("synthetic", target, contrast)

    assert isinstance(profile, VoiceProfile)
    assert profile.target_doc_count == 5
    assert profile.contrast_doc_count == 5
    assert len(profile.feature_stats) == len(FEATURE_NAMES)

    axis_norm_sq = sum(weight * weight for weight in profile.directional_axis)
    assert axis_norm_sq == pytest.approx(1.0, rel=1e-6)

    target_proj = sum(z * w for z, w in zip(profile.target_centroid_z, profile.directional_axis, strict=True))
    contrast_proj = sum(
        z * w for z, w in zip(profile.contrast_centroid_z, profile.directional_axis, strict=True)
    )
    assert target_proj > contrast_proj

    first_stat = profile.feature_stats[0]
    last_stat = profile.feature_stats[-1]
    assert first_stat.cohens_d > 2.0
    assert first_stat.p_value < 0.01
    assert abs(last_stat.cohens_d) < 0.2


def test_save_and_load_profile_roundtrip_stores_no_raw_prose(tmp_path: Path) -> None:
    target_docs = [
        "Because `pg_stat` flagged sequential scans, we added a btree index on `user_id`. Queries fell to 12 ms.",
        "When shard 4 restarted, replication lagged by 800 ms. We raised the WAL buffer to 64 MB.",
        "After the 2025 rollout, checkout errors dropped from 4.2% to 0.3%. Two retries handled the rest.",
    ]
    contrast_docs = [
        "There is a compelling architecture — it streamlines scalability; moreover, the implementation fosters reliability: each layer ensures synergy, which elevates outcomes.",
        "There is a meaningful paradigm — it optimizes transformation; furthermore, the orchestration enables governance: each component drives alignment, which strengthens velocity.",
        "There is a holistic framework — it unlocks observability; additionally, the modernization delivers resilience: each capability empowers efficiency, which improves performance.",
    ]

    profile = fit_profile("demo-roundtrip", target_docs, contrast_docs)
    profile_path = tmp_path / "demo.json"
    save_profile(profile, profile_path)

    raw_json = profile_path.read_text(encoding="utf-8")
    assert "pg_stat" not in raw_json
    assert "synergy" not in raw_json
    assert "checkout errors" not in raw_json

    loaded = load_profile(profile_path)
    assert loaded == profile
