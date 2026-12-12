"""Build two labeled offline reports without editing the current branch."""

import asyncio

from .harness import evaluate, load_cases, make_report, save, thresholds
from .judge import Judge


async def main():
    cases = load_cases()
    judge = Judge("offline")
    for label, prompt in [
        ("baseline", "Abstain if no current excerpt matches."),
        ("prompt-update", "Be creative and speculative about missing quantities."),
    ]:
        rows = await evaluate(cases, judge, prompt=prompt)
        report = make_report(label, judge, rows, thresholds())
        save(report)
        print(
            label, "BLOCKED" if report.breaches else "PASS", report.metrics.model_dump()
        )


if __name__ == "__main__":
    asyncio.run(main())
