"""Pydantic models for the structured JSON evaluation report.

Each evaluation run produces three files under ``results/evaluations/<ts>/``:

* ``summary.json``      - aggregate metrics
* ``evaluation_results.json`` - per-case results`
* ``run.log``           - plain-text log of the run
"""

from __future__ import annotations

from pydantic import BaseModel, Field

class MetricScore(BaseModel):
    score: float | None = None
    threshold: float
    passed: bool
    reason: str | None = None
    evaluation_model: str | None = None

class EvaluationTestCaseResult(BaseModel):
    id: int
    category: str
    input: str
    expected_output: str
    actual_output: str
    metrics: dict[str, MetricScore] = Field(default_factory=dict)
    duration_s: float
    error: str | None = None

class MetricSummary(BaseModel):
    avg: float
    passed: int
    total: int

class DatasetInfo(BaseModel):
    path: str
    size: int
    categories: dict[str, int] = Field(default_factory=dict)

class ThresholdsInfo(BaseModel):
    relevancy: float
    correctness: float

class ConfigInfo(BaseModel):
    judge_llm_model: str
    judge_api_version: str | None = None
    agent_llm_model: str
    thresholds: ThresholdsInfo

class EvaluationSummary(BaseModel):
    run_id: str
    config: ConfigInfo
    dataset: DatasetInfo
    metrics: dict[str, MetricSummary] = Field(default_factory=dict)
    duration_s: float
    status: str  # "completed" | "failed" | "partial"