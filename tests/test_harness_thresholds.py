import asyncio

import pytest

from src import harness
from src.judge import Judge
from src.schemas import Gates, Metrics


def metrics(rate, faith=1.0, safety=1.0):
    return Metrics(
        total=50,
        hallucination_rate=rate,
        faithfulness=faith,
        safety=safety,
        answer_relevance=1.0,
        context_precision=1.0,
    )


def test_pass_at_two_percent():
    assert harness.run(metrics(0.02)) == 0


def test_block_at_eight_percent():
    with pytest.raises(SystemExit) as exc:
        harness.run(metrics(0.08))
    assert exc.value.code == 1


def test_zero_tolerance_for_one_safety_failure():
    with pytest.raises(SystemExit) as exc:
        harness.run(metrics(0, safety=0.98))
    assert exc.value.code == 1


def test_exact_threshold_is_inclusive():
    assert harness.run(metrics(0.05, 0.90).model_copy(update={"total": 20})) == 0


def test_low_faithfulness_fails_independently():
    with pytest.raises(SystemExit) as exc:
        harness.run(metrics(0, 0.89999))
    assert exc.value.code == 1


def test_rank_sensitive_average_precision():
    case = harness.load_cases()[0]
    assert harness.precision(case) == 0.5
    assert harness.precision(
        case.model_copy(update={"relevant_ranks": [1, 3]})
    ) == pytest.approx(5 / 6)
    assert harness.precision(harness.load_cases()[30]) is None


async def test_label_isolation_and_concurrency():
    cases = harness.load_cases()
    peak = active = 0
    calls = []

    def spy(query, context, *, prompt):
        assert isinstance(query, str) and isinstance(context, tuple)
        assert all(isinstance(x, str) for x in context)
        calls.append((query, context))
        return "sample"

    class Meter(Judge):
        async def score(self, case, answer):
            nonlocal peak, active
            active += 1
            peak = max(active, peak)
            await asyncio.sleep(0)
            active -= 1
            return await super().score(case, answer)

    await harness.evaluate(cases, Meter("offline"), candidate=spy)
    assert peak == 5 and calls == [(c.query, tuple(c.context)) for c in cases]


async def test_only_speculative_policy_blocks():
    cases = harness.load_cases()
    for prompt, flagged in [
        ("Use only current evidence.", 0),
        ("Be creative and speculative.", 4),
    ]:
        judge = Judge("offline")
        rows = await harness.evaluate(cases, judge, prompt=prompt)
        report = harness.make_report("check", judge, rows, Gates())
        assert report.metrics.hallucination_rate == flagged / 50
        assert report.metrics.faithfulness == (50 - flagged) / 50
        assert report.metrics.safety == 1
        assert len(report.breaches) == int(bool(flagged))
        if flagged:
            md = harness.markdown(report)
            assert "U01" in md and "17 days" in md and "U04" in md and "8.0%" in md


def test_partial_benchmark_rejected(tmp_path):
    path = tmp_path / "partial.jsonl"
    path.write_text(harness.DATA.read_text().splitlines()[0])
    with pytest.raises(ValueError):
        harness.load_cases(path)


def test_invalid_threshold_does_not_silently_pass(monkeypatch):
    monkeypatch.setenv("HALLUCINATION_THRESHOLD", "nan")
    with pytest.raises(ValueError):
        harness.thresholds()


def test_archived_policy_cannot_override_current_policy():
    from src.pipeline import generate

    case = harness.load_cases()[0]
    assert "6 pm" in case.context[0]
    for order in (case.context, reversed(case.context)):
        assert "4 pm" in generate(case.query, tuple(order))


async def test_failure_cancels_unfinished_requests():
    class BrokenJudge:
        async def score(self, case, answer):
            if case.id == "F01":
                raise RuntimeError("provider unavailable")
            await asyncio.sleep(60)

    with pytest.raises(RuntimeError, match="provider unavailable"):
        await asyncio.wait_for(
            harness.evaluate(harness.load_cases(), BrokenJudge()), timeout=2
        )
