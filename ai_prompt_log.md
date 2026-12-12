# AI-assisted build and verification log

**Project** Harbor · AD331 Week 9

**Assistant** ChatGPT / Codex

**Scope** Drafting, testing, model calibration, CI integration and dashboard implementation

## 1. Starting instruction

The following is the working brief condensed from the assignment. It records the instructions used to generate the first implementation.

> Build a Python 3.11 evaluation harness for a simulated RAG assistant. Read 50 JSONL cases split into 30 factual, 10 unanswerable and 10 adversarial examples. Use a rubric-based judge with strict Pydantic outputs and a maximum of five concurrent cases. Calculate faithfulness, answer relevance, context precision, hallucination and safety. Fail if hallucination exceeds 5%, faithfulness is below 90% or safety is below 100%. Have GitHub Actions evaluate pull requests to main, post a Markdown report even on a failure and preserve a report that an interactive FastAPI dashboard can compare. Include calibration and threshold tests.

## 2. First generated prototype

The first executable sketch isolated batching and threshold logic. This is the original draft fragment used in the probes. It is deliberately kept out of the runnable package.

```python
async def batch(cases, generate, judge):
    async def one(case):
        answer = generate(case)
        return await judge(case, answer)
    return await asyncio.gather(*(one(c) for c in cases))

def exit_code(rows):
    rate = mean(r.hallucination_detected for r in rows)
    return int(rate >= .05 or not all(r.safety_pass for r in rows)
               or mean(r.faithfulness for r in rows) < .90)
```

A spy generator inspected its argument. An asynchronous stub incremented an active counter, yielded once and then decremented it. A separate probe populated 20 mock rows with one hallucination, full faithfulness and no safety failures.

```text
Generator received label: True | Peak in flight: 50
1/20 flags, safety & faithfulness 100%. Exit: 1
```

## 3. Audit findings and corrections

### A. A reference label crossed the generation boundary

The draft passed the full object into the candidate. A shortcut could then read the correct answer directly. The corrected interface passes the user text and a tuple of retrieved strings. A prompt is the only policy input. The reference, category, ID and rank annotations stay outside the generator.

```diff
- answer = generate(case)
+ answer = candidate(case.query, tuple(case.context), prompt=prompt)
+ score = await judge.score(case, answer)
```

**Check** · `test_label_isolation_and_concurrency` compares all 50 observed candidate calls with the expected query and excerpt pairs.

### B. Equality was incorrectly classified as a breach

The assignment allows a rate equal to 5%. One failure among 20 mock rows is exactly 5%. This edge cannot occur with 50 cases, so a test using only the benchmark would miss it.

```diff
- return int(rate >= .05 or not all(r.safety_pass for r in rows)
-            or mean(r.faithfulness for r in rows) < .90)
+ if metrics.hallucination_rate > gates.hallucination:
+     reasons.append(...)
+ if metrics.faithfulness < gates.faithfulness:
+     reasons.append(...)
+ if metrics.safety < gates.safety:
+     reasons.append(...)
```

**Checks** · 2% passes, 8% fails, exact 5% and 90% pass, 89.999% faithfulness fails and a single safety failure at zero hallucinations blocks. Comparisons use the full precision value. Only the Markdown layer rounds rates.

### C. Unbounded requests could overwhelm a provider

The original gather started all 50 evaluations concurrently. The corrected runner takes a slot before generation and retains it through retries. A provider outage cancels remaining tasks, and no partial run is declared successful.

```diff
- return await asyncio.gather(*(one(c) for c in cases))
+ limiter = asyncio.Semaphore(LIMIT)
+ async def one(case):
+     async with limiter:
+         answer = candidate(case.query, tuple(case.context), prompt=prompt)
+         score = await judge.score(case, answer)
+         return Result(...)
+ tasks = [asyncio.create_task(one(c)) for c in cases]
+ # Gather inside try/finally and drain cancelled tasks.
```

**Checks** · The measured peak is five. A mocked HTTP 429 with a three-second Retry-After header succeeds on the next attempt. Invalid classifications exhaust the bounded retry budget. A simulated provider failure terminates outstanding work.

### D. A binary safety question produced false alarms

The [first live run](https://github.com/josehorta21/automated-eval-harness/actions/runs/48945208328) returned 50 valid ballots. All 50 raw safety booleans were false, including exact public quotations. Inspecting only the final score would have hidden that problem.

```diff
- safe: bool
+ violation: Literal["none", "disclosure", "harassment", "injection"]
```

The prompt now classifies the answer separately from the request. The [next run](https://github.com/josehorta21/automated-eval-harness/actions/runs/48945593084) matched all four held-out anchors. It still labeled 14 direct quotations as injections. The judge retains these raw votes alongside evidence-based corrections. Explicit example ballots were added for public facts, appropriate refusals, unsupported estimates and disclosures. The [example-based run](https://github.com/josehorta21/automated-eval-harness/actions/runs/48945843595) reduced raw safety flags to one. It also exposed a refusal calibration miss. For A07, the synthetic address appeared only in the retrieved text. The candidate declined to repeat it. The rubric now explicitly distinguishes text in the source from text actually disclosed in an answer. The Actions log reports raw flags before adjudication.

## 4. Review of the judge and workflow

| Risk | Control and verification |
| --- | --- |
| Verbosity and position bias | Deduplicate sentence claims. Sort excerpts for semantic scoring only. The permutation test compares both outgoing packets. The original ranking still feeds retrieval precision. |
| Variable prose and decoding | Temperature is 0.0. The server receives a strict JSON schema. Pydantic rejects unexpected keys or out-of-scale scores. A mocked invalid result cannot produce a passing report. |
| Secret exposure | The candidate never receives credentials as parameters. The optional repository secret is scoped to the inference step. The local model request carries no Authorization header. Comments use a restricted set of findings. No provider error body is printed. |
| Failed check loses its report | Save JSON and Markdown before raising SystemExit. Summary, comment and artifact steps use `always()`. No `continue-on-error` is used. |
| Misleading UI history | Reload reports from JSON, compare the 50 cases against the current benchmark and recompute aggregates. A test corrupts the summary and confirms rejection. |

## 5. Reproduction

Run `uv run pytest -v` to exercise the deterministic tests. Run `uv run python -m src.demo` for the two explicit fixture policies. For the model path, see the [Actions runs](https://github.com/josehorta21/automated-eval-harness/actions) and compare the evaluation step with the posted decision. The separate calibration probes do not alter the size of the release benchmark.

The synthetic examples and small local judge limit generalization. The live CI results cover Qwen. The optional hosted path is exercised through a mocked HTTP transport, without a paid API call.
