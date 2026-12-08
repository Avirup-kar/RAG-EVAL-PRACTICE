# eval_retriever.py
import json
import os

from deepeval.models import DeepEvalBaseLLM
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric
from groq import AsyncGroq, Groq
from openai import OpenAI, AsyncOpenAI
import openai

from src.retriever import build_retriever
from evals.harness import load_goldens, summarize_by_metric, print_summary

load_dotenv()


import asyncio
import re
import time


class GeminiJudge(DeepEvalBaseLLM):
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv("JUDGE_MODEL", "gemini-3.1-flash-lite")
        key = os.getenv("GOOGLE_API_KEY")
        url = "https://generativelanguage.googleapis.com/v1beta/openai/"
        self.client = OpenAI(api_key=key, base_url=url, max_retries=0)
        self.async_client = AsyncOpenAI(api_key=key, base_url=url, max_retries=0)
        self._lock = None

    def load_model(self):
        return self.client

    def get_model_name(self):
        return self.model_name

    def _args(self, prompt, schema):
        if schema is None:
            return dict(model=self.model_name, temperature=0,
                        messages=[{"role": "user", "content": prompt}])
        system = f"Respond ONLY with valid JSON matching this schema:\n{json.dumps(schema.model_json_schema())}"
        return dict(model=self.model_name, temperature=0,
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": prompt}])

    @staticmethod
    def _clean(obj):
        if isinstance(obj, dict):
            return {k: GeminiJudge._clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [GeminiJudge._clean(x) for x in obj if x != ""]
        return obj

    @staticmethod
    def _parse(resp, schema):
        text = resp.choices[0].message.content
        if not schema:
            return text
        start, end = text.find("{"), text.rfind("}")
        return schema(**GeminiJudge._clean(json.loads(text[start:end + 1])))

    @staticmethod
    def _wait_time(err, attempt):
        m = re.search(r"(?:try again|retry) in ([\d.]+)\s*s", str(err))
        return (float(m.group(1)) if m else 5 * (attempt + 1)) + 1

    def generate(self, prompt, schema=None):
        for attempt in range(10):
            try:
                resp = self.client.chat.completions.create(**self._args(prompt, schema))
                return self._parse(resp, schema)
            except openai.RateLimitError as e:
                time.sleep(self._wait_time(e, attempt))
        raise RuntimeError("Rate limit: gave up after 10 retries")

    async def a_generate(self, prompt, schema=None):
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            for attempt in range(10):
                try:
                    resp = await self.async_client.chat.completions.create(**self._args(prompt, schema))
                    return self._parse(resp, schema)
                except openai.RateLimitError as e:
                    await asyncio.sleep(self._wait_time(e, attempt))
        raise RuntimeError("Rate limit: gave up after 10 retries")  # Gemini judge; differs from the earlier Groq runs

GOLDEN_PATH = "goldens/retriever_goldens.json"
JUDGE_MODEL = GeminiJudge()   # NOTE: differs from the other evals (gpt-4o-mini)
THRESHOLD = 0.7


def run(retriever):
    # 1. LOAD the golden set --- the fixed, human-authored truth
    goldens = load_goldens(GOLDEN_PATH)[:6]

    # 2. RUN THE INJECTED RETRIEVER on each question to fill retrieval_context,
    #    then build one test case per golden.
    test_cases = []
    for g in goldens:
        retrieved = retriever.invoke(g["query"])
        retrieval_context = [doc.page_content for doc in retrieved]

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                expected_output=g["ideal_answer"],
                retrieval_context=retrieval_context,
                actual_output="(generator not evaluated in this run)",
            )
        )

    # 3. THE METRICS --- recall (did we miss?) and precision (ranked well?)
    metrics = [
        ContextualRecallMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True, async_mode=False),
        ContextualPrecisionMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True, async_mode=False)
    ]

    # 4. EVALUATE --- every metric on every case, batched + parallel, printed report.
    #    hyperparameters travel with the run so the report is tagged with the config.
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        hyperparameters={
            "retriever": "base_k5",          # vs "reranked" when you swap it in
            "embedding_model": "gemini-embedding-001",
            "chunk_size": 750,
            "chunk_overlap": 100,
            "top_k": 5,
            "judge_model": JUDGE_MODEL.get_model_name(),
            "golden_set": GOLDEN_PATH,
        },
    )
    return result


def run_local():
    """Standalone convenience: build the retriever, then run."""
    return run(build_retriever())


if __name__ == "__main__":
    print("retriever", run_local())