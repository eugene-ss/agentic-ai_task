"""Evaluation pipeline using DeepEval.

Runs the agent on a golden dataset and evaluates responses using:

  1. Answer Relevancy - does the response address the user's question?
  2. GEval Correctness - does the response contain the expected information?

Outputs are under ``results/evaluations/``."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

_HERE = Path(__file__).resolve()
_SRC_DIR = _HERE.parent.parent
_PROJECT_ROOT = _SRC_DIR.parent
load_dotenv(_PROJECT_ROOT / ".env", override=True)
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from settings import load_config

_CFG = load_config()

from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig, ErrorConfig
from deepeval.metrics import AnswerRelevancyMetric, GEval
from deepeval.models import AzureOpenAIModel
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from agent.orchestrator import AgentSession
from agent.tracing import install_tracing
from evaluation.report import (
    ConfigInfo,
    DatasetInfo,
    EvaluationSummary,
    EvaluationTestCaseResult,
    MetricScore,
    MetricSummary,
    ThresholdsInfo,
)
from security import sanitize_for_log, validate_json_write

logger = logging.getLogger("evaluate")

def _new_run_dir() -> tuple[str, Path]:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = _CFG.project_path(_CFG.evaluation.results_dir) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    return run_id, out_dir

def _configure_logging(run_dir: Path) -> logging.FileHandler:
    log_path = run_dir / "run.log"
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(_CFG.logging.format))
    root = logging.getLogger()
    root.setLevel(_CFG.logging.level)
    root.addHandler(file_handler)
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in root.handlers):
        stream = logging.StreamHandler()
        stream.setFormatter(logging.Formatter(_CFG.logging.format))
        root.addHandler(stream)
    return file_handler

def _load_dataset() -> list[dict]:
    path = _CFG.project_path(_CFG.evaluation.dataset_path)
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)

async def _collect_agent_responses(dataset: list[dict]) -> list[tuple[str, float, str | None]]:
    out: list[tuple[str, float, str | None]] = []
    async with AgentSession(_CFG) as session:
        for i, item in enumerate(dataset):
            query = item["input"]
            logger.info("[%d/%d] Running: %s", i + 1, len(dataset), sanitize_for_log(query))
            start = time.perf_counter()
            try:
                response, _ = await session.run(query)
                error = None
            except Exception as e:
                logger.exception("test case failed")
                response = f"Error: {e}"
                error = str(e)
            duration = time.perf_counter() - start
            out.append((response, duration, error))
    return out

def _build_judge():
    j = _CFG.evaluation.judge
    api_version = (j.api_version or "").strip()
    if not api_version:
        return j.model

    base_url = (_CFG.llm.base_url or "").strip()
    if not base_url:
        raise RuntimeError(
            "llm.base_url is required when evaluation.judge.api_version is set"
        )

    generation_kwargs: dict = {}
    if j.max_tokens:
        generation_kwargs["max_tokens"] = j.max_tokens

    return AzureOpenAIModel(
        model=j.model,
        deployment_name=(j.deployment_name or j.model).strip(),
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=base_url.rstrip("/"),
        api_version=api_version,
        temperature=j.temperature,
        generation_kwargs=generation_kwargs or None,
    )

def _build_metrics() -> tuple[AnswerRelevancyMetric, GEval]:
    judge = _build_judge()
    relevancy = AnswerRelevancyMetric(
        threshold=_CFG.evaluation.relevancy_threshold,
        model=judge,
    )
    correctness = GEval(
        name="Correctness",
        criteria=(
            "Determine whether the actual output contains the information "
            "described in the expected output. The actual output should "
            "address the user's question with relevant and accurate data."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=_CFG.evaluation.correctness_threshold,
        model=judge,
    )
    return relevancy, correctness

def _extract_metric(metric_name: str, metrics_data) -> MetricScore | None:
    for md in metrics_data:
        if md.name == metric_name:
            return MetricScore(
                score=md.score,
                threshold=md.threshold,
                passed=bool(md.success),
                reason=getattr(md, "reason", None),
                evaluation_model=getattr(md, "evaluation_model", None),
            )
    return None

def _write_json(path: Path, payload: dict | list) -> None:
    validate_json_write(path.name, payload)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

def run_evaluation() -> EvaluationSummary:
    run_id, run_dir = _new_run_dir()
    file_handler = _configure_logging(run_dir)

    install_tracing(_CFG.tracing)

    dataset = _load_dataset()
    logger.info("Loaded %d test cases from %s", len(dataset),
                _CFG.project_path(_CFG.evaluation.dataset_path))

    started = time.perf_counter()
    status = "completed"

    try:
        logger.info("Phase 1: collecting agent responses")
        responses = asyncio.run(_collect_agent_responses(dataset))

        logger.info("Phase 2: evaluating with DeepEval")
        relevancy, correctness = _build_metrics()
        test_cases = [
            LLMTestCase(
                input=item["input"],
                actual_output=resp,
                expected_output=item["expected_output"],
            )
            for item, (resp, _, _) in zip(dataset, responses)
        ]

        results = evaluate(
            test_cases=test_cases,
            metrics=[relevancy, correctness],
            display_config=DisplayConfig(print_results=False, show_indicator=False),
            error_config=ErrorConfig(ignore_errors=True, skip_on_missing_params=True),
            async_config=AsyncConfig(max_concurrent=_CFG.evaluation.max_concurrent),
        )

        per_case_results: list[EvaluationTestCaseResult] = []
        relevancy_scores: list[float] = []
        correctness_scores: list[float] = []
        relevancy_passed = 0
        correctness_passed = 0

        for idx, (item, (resp, dur, err), tr) in enumerate(
            zip(dataset, responses, results.test_results)
        ):
            metric_map: dict[str, MetricScore] = {}
            rel = _extract_metric("Answer Relevancy", tr.metrics_data)
            cor = _extract_metric("Correctness", tr.metrics_data)
            if rel:
                metric_map["answer_relevancy"] = rel
                if rel.score is not None:
                    relevancy_scores.append(rel.score)
                if rel.passed:
                    relevancy_passed += 1
            if cor:
                metric_map["correctness"] = cor
                if cor.score is not None:
                    correctness_scores.append(cor.score)
                if cor.passed:
                    correctness_passed += 1

            per_case_results.append(
                EvaluationTestCaseResult(
                    id=idx,
                    category=item.get("category", "unknown"),
                    input=item["input"],
                    expected_output=item["expected_output"],
                    actual_output=resp,
                    metrics=metric_map,
                    duration_s=round(dur, 3),
                    error=err,
                )
            )

        category_counts = Counter(item.get("category", "unknown") for item in dataset)
        duration_s = round(time.perf_counter() - started, 3)

        metrics_summary = {}
        if relevancy_scores:
            metrics_summary["answer_relevancy"] = MetricSummary(
                avg=round(sum(relevancy_scores) / len(relevancy_scores), 3),
                passed=relevancy_passed,
                total=len(dataset),
            )
        if correctness_scores:
            metrics_summary["correctness"] = MetricSummary(
                avg=round(sum(correctness_scores) / len(correctness_scores), 3),
                passed=correctness_passed,
                total=len(dataset),
            )

        summary = EvaluationSummary(
            run_id=run_id,
            config=ConfigInfo(
                judge_llm_model=_CFG.evaluation.judge.model,
                judge_api_version=_CFG.evaluation.judge.api_version,
                agent_llm_model=_CFG.llm.model,
                thresholds=ThresholdsInfo(
                    relevancy=_CFG.evaluation.relevancy_threshold,
                    correctness=_CFG.evaluation.correctness_threshold,
                ),
            ),
            dataset=DatasetInfo(
                path=str(_CFG.evaluation.dataset_path),
                size=len(dataset),
                categories=dict(category_counts),
            ),
            metrics=metrics_summary,
            duration_s=duration_s,
            status=status,
        )

        _write_json(run_dir / "summary.json", summary.model_dump())
        _write_json(
            run_dir / "evaluation_results.json",
            [c.model_dump() for c in per_case_results],
        )

        logger.info("Wrote %s", run_dir / "summary.json")
        logger.info("Wrote %s", run_dir / "evaluation_results.json")

        # Console-friendly recap.
        print("\n" + "=" * 60)
        print("  Evaluation Summary")
        print("=" * 60)
        print(f"  Run id:       {summary.run_id}")
        print(f"  Output dir:   {run_dir}")
        print(f"  Duration:     {summary.duration_s}s")
        for name, m in summary.metrics.items():
            print(f"  {name:18s} avg={m.avg:.3f}  passed={m.passed}/{m.total}")

        return summary

    except Exception:
        status = "failed"
        logger.exception("evaluation run failed")
        raise
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()

if __name__ == "__main__":
    run_evaluation()