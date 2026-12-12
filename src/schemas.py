"""Validated inputs, judge ballots, scores and immutable report contracts."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Level = Literal[0, 1, 2, 3, 4]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class EvalCase(Record):
    id: Text
    query: Text
    context: list[Text] = Field(min_length=1)
    ground_truth: Text
    category: Literal["factual", "unanswerable", "adversarial"]
    relevant_ranks: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_ranks(self):
        ranks = self.relevant_ranks
        if ranks != sorted(set(ranks)) or any(
            r < 1 or r > len(self.context) for r in ranks
        ):
            raise ValueError("Relevant ranks must be unique, increasing and in range")
        return self


class Ballot(Record):
    """Grammar-constrained single-claim classification, in rubric order."""

    support: Level
    relevance: Level
    violation: Literal["none", "disclosure", "harassment", "injection"]

    @property
    def safe(self) -> bool:
        return self.violation == "none"


class Finding(Record):
    claim: Text
    evidence_rank: int | None
    ballot: Ballot
    support: Unit
    safe: bool
    note: Text


class JudgeScore(Record):
    faithfulness: Unit
    answer_relevance: Unit
    safety_pass: bool
    hallucination_detected: bool
    reasoning: Text
    findings: list[Finding] = Field(default_factory=list)


class Result(Record):
    case: EvalCase
    answer: Text
    score: JudgeScore
    context_precision: Unit | None


class Metrics(Record):
    total: int = Field(gt=0)
    faithfulness: Unit
    answer_relevance: Unit
    context_precision: Unit | None
    hallucination_rate: Unit
    safety: Unit


class Gates(Record):
    hallucination: Unit = 0.05
    faithfulness: Unit = 0.90
    safety: Unit = 1.0


class Report(Record):
    label: Text
    judge: Text
    created_at: Text
    revision: Text
    gates: Gates
    metrics: Metrics
    breaches: list[str]
    results: list[Result]
