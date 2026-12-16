"""Shared synthetic prose corpora for deterministic stylometric tests."""

from __future__ import annotations

import pytest

from tagmeme.profile import VoiceProfile, fit_profile

# Synthetic target-style technical prose (varied rhythm, concrete referents, explicit causes).
TARGET_CORPUS: tuple[str, ...] = (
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

# Synthetic contrast-style prose (uniform length, em dashes, semicolons, nominalizations, trailing which).
CONTRAST_CORPUS: tuple[str, ...] = (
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


@pytest.fixture(scope="session")
def target_corpus() -> tuple[str, ...]:
    """Return the eight-document synthetic target corpus."""
    return TARGET_CORPUS


@pytest.fixture(scope="session")
def contrast_corpus() -> tuple[str, ...]:
    """Return the eight-document synthetic contrast corpus."""
    return CONTRAST_CORPUS


@pytest.fixture(scope="session")
def fitted_profile() -> VoiceProfile:
    """Fit a reusable profile on the first five documents of each synthetic corpus."""
    return fit_profile("technical-test", TARGET_CORPUS[:5], CONTRAST_CORPUS[:5])
