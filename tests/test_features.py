"""Unit tests for closed-form linguistic feature extraction."""

from __future__ import annotations

import pytest

from tagmeme.features import FEATURE_NAMES, FEATURE_SPECS, extract_features
from tagmeme.ir import parse_document


def test_feature_registry_defines_surface_and_structural_categories() -> None:
    categories = {spec.category for spec in FEATURE_SPECS}

    assert categories == {"surface", "structural"}
    assert len(FEATURE_NAMES) == len(FEATURE_SPECS)
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)


def test_extract_features_handles_empty_document() -> None:
    report = extract_features(parse_document(""))

    assert len(report.vector) == len(FEATURE_NAMES)
    assert all(value == 0.0 for value in report.vector)


def test_extract_features_detects_punctuation_connectives_and_openers() -> None:
    text = (
        "There is a clear trade-off — the cache speeds reads; however, it adds memory overhead: "
        "each shard uses 512 MB, which increases restart time.\n\n"
        "Because `Redis` evicts cold keys, the worker falls back to PostgreSQL 16."
    )

    report = extract_features(parse_document(text))

    assert report.values["em_dash_rate"] > 0.0
    assert report.values["semicolon_rate"] > 0.0
    assert report.values["colon_rate"] > 0.0
    assert report.values["expletive_opener_rate"] == pytest.approx(0.5)
    assert report.values["trailing_which_rate"] == pytest.approx(0.5)
    assert report.values["logical_connective_rate"] >= 1.0
    assert report.values["concrete_referent_rate"] > 0.0
    assert 1 in report.locations["expletive_opener_rate"]
    assert 1 in report.locations["trailing_which_rate"]


def test_extract_features_separates_varied_and_uniform_sentence_lengths() -> None:
    uniform = (
        "The worker reads one queue item now. "
        "The worker writes one clean log line. "
        "The worker sends one short reply back. "
        "The worker closes one open socket fast."
    )
    varied = (
        "Stop here. "
        "When the primary node loses quorum during a network partition, the follower waits for the "
        "election timeout before requesting votes from every reachable peer in the cluster. "
        "Then it commits."
    )

    uniform_report = extract_features(parse_document(uniform))
    varied_report = extract_features(parse_document(varied))

    assert varied_report.values["sentence_length_std"] > uniform_report.values["sentence_length_std"] * 3.0
    assert uniform_report.values["subject_opening_ratio"] > varied_report.values["subject_opening_ratio"]


def test_extract_features_counts_nominalizations() -> None:
    nominal_heavy = (
        "The implementation of authentication validation caused degradation in authorization performance."
    )
    verbal = "We checked each token before signing in, so logins stayed fast."

    nominal_report = extract_features(parse_document(nominal_heavy))
    verbal_report = extract_features(parse_document(verbal))

    assert nominal_report.values["nominalization_rate"] > verbal_report.values["nominalization_rate"]
