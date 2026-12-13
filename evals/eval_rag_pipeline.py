
# eval_rag_pipeline.py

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
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)

from src.rag_pipeline import RagPipeline
from evals.harness import load_goldens, summarize_by_metric, print_summary


load_dotenv()

GOLDEN_PATH = "goldens/faithfulness_dataset.json"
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
    # Load evaluation queries
    goldens = load_goldens(GOLDEN_PATH)

    # Run RAG pipeline for every query
    test_cases = []

    for g in goldens:
        result = rag.invoke(g["query"])

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=result["answer"],
                retrieval_context=result["context"],
            )
        )

    # Create one shared Gemini judge
    judge = GeminiJudge()

    # RAG Triad metrics
    metrics = [
        ContextualRelevancyMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
        ),
        # FaithfulnessMetric(
        #     threshold=THRESHOLD,
        #     model=judge,
        #     include_reason=True,
        # ),
        # AnswerRelevancyMetric(
        #     threshold=THRESHOLD,
        #     model=judge,
        #     include_reason=True,
        # ),
    ]

    # Evaluate
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
    )

    return summarize_by_metric(result)


# --------------------------------------------------
# 3. LOCAL EXECUTION
# --------------------------------------------------

def run_local():
    rag = RagPipeline()
    return run(rag)


if __name__ == "__main__":
    print_summary("rag_pipeline", run_local())
