# eval_application.py

import os
import json
import re
import time
import asyncio

from dotenv import load_dotenv
from google import genai
from google.genai import types, errors

from deepeval import evaluate
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric

from src.rag_pipeline import RagPipeline
from evals.harness import load_goldens, summarize_by_metric, print_summary


load_dotenv()

GOLDEN_PATH = "goldens/correctness_goldens.json"
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-3.1-flash-lite")
THRESHOLD = 0.7


# --------------------------------------------------
# 1. GEMINI JUDGE
# --------------------------------------------------

class GeminiJudge(DeepEvalBaseLLM):

    MAX_RETRIES = 8

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or JUDGE_MODEL

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY is missing.")

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=60_000),
        )

        self._sem = None

    def load_model(self):
        return self.client

    def get_model_name(self):
        return self.model_name

    def _config(self, schema):
        if schema is None:
            return types.GenerateContentConfig(temperature=0)

        return types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
        )

    @staticmethod
    def _clean(obj):
        if isinstance(obj, dict):
            return {
                k: GeminiJudge._clean(v)
                for k, v in obj.items()
            }

        if isinstance(obj, list):
            return [
                GeminiJudge._clean(x)
                for x in obj if x != ""
            ]

        return obj

    @staticmethod
    def _parse(resp, schema):
        text = resp.text

        if not schema:
            return text

        start, end = text.find("{"), text.rfind("}")

        if start == -1 or end == -1:
            raise ValueError("Gemini did not return valid JSON.")

        return schema(
            **GeminiJudge._clean(
                json.loads(text[start:end + 1])
            )
        )

    @staticmethod
    def _wait_time(err, attempt):
        match = re.search(
            r"(?:try again|retry) in ([\d.]+)\s*s",
            str(err),
            re.I,
        )

        wait = float(match.group(1)) if match else 5 * (attempt + 1)

        return min(wait, 60) + 1

    @staticmethod
    def _check_fatal(e):
        if isinstance(e, errors.APIError) and e.code == 429:
            message = str(e)

            if "PerDay" in message or "per day" in message.lower():
                raise RuntimeError(
                    "Gemini daily quota exhausted. Switch model or wait."
                ) from e

    @staticmethod
    def _retryable(e):
        if isinstance(e, errors.APIError):
            return e.code in (429, 500, 503, 504)

        name = type(e).__name__.lower()

        return (
            isinstance(e, (TimeoutError, asyncio.TimeoutError))
            or any(
                key in name
                for key in ("timeout", "disconnect", "connection")
            )
        )

    def generate(self, prompt, schema=None):
        for attempt in range(self.MAX_RETRIES):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=self._config(schema),
                )

                return self._parse(response, schema)

            except Exception as e:
                self._check_fatal(e)

                if not self._retryable(e):
                    raise

                time.sleep(self._wait_time(e, attempt))

        raise RuntimeError("Gemini judge gave up after retries.")

    async def a_generate(self, prompt, schema=None):
        if self._sem is None:
            self._sem = asyncio.Semaphore(3)

        for attempt in range(self.MAX_RETRIES):
            try:
                async with self._sem:
                    response = await self.client.aio.models.generate_content(
                        model=self.model_name,
                        contents=prompt,
                        config=self._config(schema),
                    )

                return self._parse(response, schema)

            except Exception as e:
                self._check_fatal(e)

                if not self._retryable(e):
                    raise

                await asyncio.sleep(
                    self._wait_time(e, attempt)
                )

        raise RuntimeError("Gemini judge gave up after retries.")


# --------------------------------------------------
# 2. EVALUATION
# --------------------------------------------------

def run(rag):
    # Load queries + ideal answers
    goldens = load_goldens(GOLDEN_PATH)

    # Run the RAG pipeline for every query
    test_cases = []

    for g in goldens:
        result = rag.invoke(g["question"])

        test_cases.append(
            LLMTestCase(
                input=g["question"],
                actual_output=result["answer"],
                expected_output=g["ideal_answer"],
            )
        )

    # Create one shared Gemini judge
    judge = GeminiJudge()

    # CORRECTNESS --- reference-based, judges TRUTH (not coverage or length)
    correctness = GEval(
        name="Correctness",
        evaluation_steps=[
            "Compare only the factual claims in the actual output against the expected output.",
            "A claim is wrong only if it CONTRADICTS the expected output or is factually false. Judge truth, not completeness.",
            "A factually accurate answer must score at least 0.9 even if it is shorter or covers fewer points than the expected output.",
            "Do NOT deduct for brevity, missing elaboration, or omitted points --- omissions are not errors here.",
            "Additional correct information must NEVER lower the score.",
        ],
        rubric=[
            Rubric(score_range=(9, 10), expected_outcome="All stated claims are factually correct and consistent. No contradictions. Brevity is fine."),
            Rubric(score_range=(5, 8),  expected_outcome="Mostly correct but one minor inaccuracy."),
            Rubric(score_range=(0, 4),  expected_outcome="Contains a clear factual error or a claim that contradicts the expected output."),
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
        threshold=THRESHOLD,
        model=judge,
        strict_mode=False,
    )

    # COMPLETENESS --- reference-based, judges COVERAGE (not correctness)
    completeness = GEval(
        name="Completeness",
        evaluation_steps=[
            "Identify the key points contained in the expected output.",
            "Check how many of those key points are addressed in the actual output.",
            "Penalize the actual output for each key point from the expected output that it omits or only partially covers.",
            "Judge coverage only. Do NOT lower the score because a covered point is stated incorrectly --- factual correctness is judged separately.",
            "Do NOT penalize the actual output for adding extra information beyond the expected output.",
        ],
        rubric=[
            Rubric(score_range=(9, 10), expected_outcome="Addresses essentially all key points in the expected output."),
            Rubric(score_range=(5, 8),  expected_outcome="Covers the main key points but misses one or more."),
            Rubric(score_range=(0, 4),  expected_outcome="Misses several key points; only partially covers the expected output."),
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
        threshold=THRESHOLD,
        model=judge,
        strict_mode=False,
    )

    # STYLE --- reference-free, judges TONE only (note: no EXPECTED_OUTPUT)
    style = GEval(
        name="Style",
        evaluation_steps=[
            "Judge only the teaching style and tone of the actual output, not whether it is factually correct or complete.",
            "Reward an intuitive, explanatory tone: plain language, the idea explained before any formula or jargon, and technical terms briefly unpacked when used.",
            "Reward a direct, conversational register written in prose, as a CampusX lecture would explain it out loud, rather than a dry, formal, or bullet-list tone.",
            "An analogy or concrete example is a BONUS when the concept is abstract, but a clear, direct, well-explained answer is fully acceptable and must NOT be penalized for not having one.",
            "Penalize answers that are stiff, bureaucratic, structured as a bare list with no explanation, or that use unexplained jargon.",
            "Do NOT reward or penalize based on correctness, completeness, or length --- only on style and tone.",
        ],
        rubric=[
            Rubric(score_range=(9, 10), expected_outcome="Clearly in a CampusX teaching voice: intuitive, conversational prose that explains before it formalizes."),
            Rubric(score_range=(7, 8),  expected_outcome="Clear, conversational, and well-explained in prose. Fully acceptable even without an analogy or example."),
            Rubric(score_range=(4, 6),  expected_outcome="Understandable but somewhat flat, formal, or list-heavy in places."),
            Rubric(score_range=(0, 3),  expected_outcome="Dry, stiff, bare-list, jargon-heavy, or robotic; does not read like a teaching explanation."),
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        threshold=THRESHOLD,
        model=judge,
        strict_mode=False,
    )

    # Evaluate --- all three together
    result = evaluate(
        test_cases=test_cases,
        metrics=[correctness, completeness, style],
    )

    return summarize_by_metric(result)


# --------------------------------------------------
# 3. LOCAL EXECUTION
# --------------------------------------------------

def run_local():
    rag = RagPipeline()
    return run(rag)


if __name__ == "__main__":
    print_summary("application", run_local())