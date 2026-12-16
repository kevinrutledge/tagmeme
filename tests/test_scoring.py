"""Unit tests for directional scoring, foregrounding, referee warnings, and held-out AUROC."""

from __future__ import annotations

import pytest

from tagmeme.features import FEATURE_NAMES, FeatureReport, extract_features
from tagmeme.ir import parse_document
from tagmeme.profile import VoiceProfile, fit_profile, fit_profile_from_vectors
from tagmeme.scoring import (
    compute_auroc,
    raw_euclidean_distance,
    score_feature_report,
    score_text,
)

# Clean synthetic target-style technical prose (varied rhythm, concrete referents, explicit causes).
TARGET_CORPUS = (
    (
        "Stop and check the queue depth first. When `redis-02` hit 85% memory during the 14:00 traffic spike, "
        "evictions pushed p99 read latency from 4 ms to 92 ms. Because the worker retried immediately without "
        "jitter, three shards stalled for 18 seconds.\n\n"
        "We capped retries at 3 attempts and added a 250 ms backoff floor. Latency returned to 5 ms."
    ),
    (
        "The schema migration failed on row 481920. Because `orders.currency` still allowed nulls from the "
        "2023 backfill, PostgreSQL 16 rejected the `NOT NULL` constraint. We rolled back in 40 seconds.\n\n"
        "Next, we ran a chunked update in batches of 5000 rows so replication lag stayed under 120 ms. "
        "The second attempt finished cleanly."
    ),
    (
        "Read the flamegraph before touching the compiler flags. On `aarch64`, 62% of CPU time went to JSON "
        "parsing inside `ingest_batch`. Although the network pool had 16 idle connections, one parser thread "
        "bottlenecked the entire pipeline.\n\n"
        "Switching to streaming chunks cut wall time from 11.4 seconds to 2.9 seconds."
    ),
    (
        "Three flaky tests blocked `main` all morning. Each failure traced back to a shared SQLite file in "
        "`/tmp/cache.db` where parallel workers collided on WAL checkpoints. Moving fixtures to `tmp_path` "
        "removed the race.\n\n"
        "After 50 consecutive runs on CI, zero failures appeared."
    ),
    (
        "Don't cache errors by default. Yesterday, a 503 response from `billing-api` stayed in Varnish for "
        "300 seconds because the upstream header omitted `Cache-Control: no-store`. Customers saw stale "
        "failures long after the pod recovered.\n\n"
        "Adding a status check in `vcl_backend_response` stopped 5xx caching immediately."
    ),
    (
        "Measure the baseline before tuning batch size. When we doubled `prefetch_count` from 32 to 64 on "
        "RabbitMQ, throughput rose 8%, yet worker RSS jumped from 410 MB to 1.2 GB and triggered OOM kills.\n\n"
        "Setting `prefetch_count` to 24 kept RSS below 520 MB and held throughput within 2% of peak."
    ),
    (
        "Check the lock order in `reconcile_ledger`. Thread A acquires `accounts_mutex` before `holds_mutex`, "
        "whereas thread B acquires them in reverse during refund cancellation. Under 40 concurrent requests, "
        "the two paths deadlock within 6 seconds.\n\n"
        "Sorting lock IDs ascending eliminated the deadlock."
    ),
    (
        "Keep the retry budget bounded. During the `us-west-2` packet loss window, client retries multiplied "
        "ingress traffic by 4.5x and saturated the Envoy ingress proxy. Because circuit breakers tripped "
        "after 200 errors, recovery took 9 minutes.\n\n"
        "A 10% per-minute retry cap kept ingress stable in the next game day."
    ),
)

# Clean synthetic contrast-style prose (uniform length, em dashes, semicolons, nominalizations, trailing which).
CONTRAST_CORPUS = (
    (
        "There is a compelling transformation in system architecture — orchestration improves scalability; "
        "furthermore, implementation governance establishes reliability: consistent standardization drives "
        "alignment, which elevates operational resilience across modernization initiatives.\n\n"
        "There is a foundational capability in platform engineering — observability enhances visibility; "
        "moreover, automation verification strengthens accountability: disciplined prioritization enables "
        "velocity, which sustains organizational effectiveness."
    ),
    (
        "There is a strategic consideration in infrastructure modernization — containerization accelerates "
        "deployment; additionally, configuration validation simplifies administration: structured "
        "standardization fosters predictability, which improves delivery performance.\n\n"
        "There is an essential dimension in reliability management — instrumentation clarifies utilization; "
        "furthermore, coordination optimization reinforces stability: proactive governance maintains "
        "alignment, which supports execution quality."
    ),
    (
        "There is a notable advantage in distributed architecture — modularization encourages adaptability; "
        "moreover, verification automation reduces fragmentation: systematic integration facilitates "
        "collaboration, which enhances productivity across engineering organizations.\n\n"
        "There is a clear opportunity in workflow optimization — prioritization streamlines communication; "
        "additionally, documentation consolidation builds consistency: transparent governance encourages "
        "accountability, which strengthens long-term sustainability."
    ),
    (
        "There is a meaningful shift in software methodology — abstraction simplifies complexity; "
        "furthermore, evaluation instrumentation promotes clarity: comprehensive standardization supports "
        "maintainability, which accelerates innovation across product teams.\n\n"
        "There is a crucial requirement in operational excellence — remediation coordination minimizes "
        "disruption; moreover, capacity optimization stabilizes utilization: iterative refinement cultivates "
        "resilience, which ensures dependable outcomes."
    ),
    (
        "There is a significant benefit in service decomposition — isolation promotes independence; "
        "additionally, observability standardization clarifies dependencies: structured verification "
        "mitigates regression, which protects customer satisfaction.\n\n"
        "There is a vital consideration in lifecycle governance — deprecation communication prevents "
        "confusion; furthermore, migration facilitation improves adoption: deliberate coordination "
        "sustains alignment, which strengthens architectural coherence."
    ),
    (
        "There is an important principle in platform design — consolidation reduces duplication; "
        "moreover, authentication centralization strengthens compliance: automated validation improves "
        "consistency, which elevates security posture across environments.\n\n"
        "There is a persistent challenge in enterprise coordination — fragmentation slows iteration; "
        "additionally, rationalization initiatives restore clarity: unified governance accelerates "
        "onboarding, which reinforces delivery predictability."
    ),
    (
        "There is a decisive factor in telemetry adoption — correlation accelerates investigation; "
        "furthermore, aggregation standardization simplifies visualization: continuous calibration "
        "refines prioritization, which optimizes incident resolution.\n\n"
        "There is a recurring theme in reliability engineering — automation diminishes toil; "
        "moreover, documentation modernization improves discoverability: consistent instrumentation "
        "fosters transparency, which enhances operational maturity."
    ),
    (
        "There is a valuable pattern in developer enablement — self-service reduces friction; "
        "additionally, template standardization ensures uniformity: integrated validation strengthens "
        "confidence, which accelerates deployment cadence.\n\n"
        "There is a central objective in platform stewardship — governance balances flexibility; "
        "furthermore, architectural rationalization clarifies ownership: disciplined alignment "
        "sustains quality, which delivers measurable value."
    ),
)


@pytest.fixture(scope="module")
def fitted_profile() -> VoiceProfile:
    """Fit a profile on the first 5 documents of each synthetic corpus."""
    return fit_profile("technical-test", TARGET_CORPUS[:5], CONTRAST_CORPUS[:5])


def test_held_out_documents_achieve_high_auroc_and_beat_raw_euclidean(
    fitted_profile: VoiceProfile,
) -> None:
    held_out_targets = TARGET_CORPUS[5:]
    held_out_contrasts = CONTRAST_CORPUS[5:]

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

    # Draft moves FURTHER toward target on feature 0 (12.0 > 10.0), moves AWAY on feature 1 (8.0 > 2.0),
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


def test_referee_flags_surface_only_and_insufficient_change(fitted_profile: VoiceProfile) -> None:
    contrast_draft = CONTRAST_CORPUS[5]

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
