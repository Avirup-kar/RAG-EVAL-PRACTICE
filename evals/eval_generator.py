
"""
evals/eval_generator.py

Component-level evaluation of the GENERATOR using Gemini as the LLM judge.
"""

import os
import json
import re
import time
import asyncio

from dotenv import load_dotenv
from google import genai
from google.genai import types, errors

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric
from deepeval.models import DeepEvalBaseLLM

from src.generator import generate
from evals.harness import load_goldens, summarize_by_metric, print_summary

load_dotenv()

GOLDEN_PATH = "goldens/faithfulness_dataset.json"
JUDGE_MODEL = "gemini-3.1-flash-lite"
THRESHOLD = 0.7


class GeminiJudge(DeepEvalBaseLLM):
    MAX_RETRIES = 8

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv(
            "JUDGE_MODEL", JUDGE_MODEL
        )

        self.client = genai.Client(
            api_key=os.getenv("GOOGLE_API_KEY"),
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
        m = re.search(
            r"(?:try again|retry) in ([\d.]+)\s*s",
            str(err),
            re.I
        )

        wait = float(m.group(1)) if m else 5 * (attempt + 1)

        return min(wait, 60) + 1

    @staticmethod
    def _check_fatal(e):
        if isinstance(e, errors.APIError) and e.code == 429:
            s = str(e)

            if "PerDay" in s or "per day" in s.lower():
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
                k in name
                for k in ("timeout", "disconnect", "connection")
            )
        )

    def generate(self, prompt, schema=None):
        for attempt in range(self.MAX_RETRIES):
            try:
                resp = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=self._config(schema),
                )

                return self._parse(resp, schema)

            except Exception as e:
                self._check_fatal(e)

                if not self._retryable(e):
                    raise

                time.sleep(self._wait_time(e, attempt))

        raise RuntimeError("Gave up after retries")

    async def a_generate(self, prompt, schema=None):
        if self._sem is None:
            self._sem = asyncio.Semaphore(3)

        for attempt in range(self.MAX_RETRIES):
            try:
                async with self._sem:
                    resp = await self.client.aio.models.generate_content(
                        model=self.model_name,
                        contents=prompt,
                        config=self._config(schema),
                    )

                return self._parse(resp, schema)

            except Exception as e:
                self._check_fatal(e)

                if not self._retryable(e):
                    raise

                await asyncio.sleep(
                    self._wait_time(e, attempt)
                )

        raise RuntimeError("Gave up after retries")


def run():
    # 1. Initialize Gemini judge
    judge = GeminiJudge()

    # 2. Load golden dataset
    goldens = load_goldens(GOLDEN_PATH)

    # 3. Generate answers using ideal context
    test_cases = []

    for g in goldens:
        context = g["ideal_context"]

        answer = generate(g["query"], context)

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=answer,
                retrieval_context=context,
            )
        )

    # 4. Metrics using Gemini as judge
    metrics = [
        FaithfulnessMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
        ),
        AnswerRelevancyMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
        ),
    ]

    # 5. Run evaluation
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
    )

    return summarize_by_metric(result)


if __name__ == "__main__":
    print_summary("generator", run())
