# eval_retriever.py
import json
import os, re, time, asyncio

from deepeval.models import DeepEvalBaseLLM
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric
from google import genai
from google.genai import types, errors

from src.retriever import build_retriever
from evals.harness import load_goldens, summarize_by_metric, print_summary
from src.reranker import RerankingRetriever

load_dotenv()


class GeminiJudge(DeepEvalBaseLLM):
    MAX_RETRIES = 8

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv("JUDGE_MODEL", "gemini-3.1-flash-lite")
        self.client = genai.Client(
            api_key=os.getenv("GOOGLE_API_KEY"),
            http_options=types.HttpOptions(timeout=60_000),  # 60s per request (ms)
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
            return {k: GeminiJudge._clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [GeminiJudge._clean(x) for x in obj if x != ""]
        return obj

    @staticmethod
    def _parse(resp, schema):
        text = resp.text
        if not schema:
            return text
        start, end = text.find("{"), text.rfind("}")
        return schema(**GeminiJudge._clean(json.loads(text[start:end + 1])))

    @staticmethod
    def _wait_time(err, attempt):
        m = re.search(r"(?:try again|retry) in ([\d.]+)\s*s", str(err), re.I)
        wait = float(m.group(1)) if m else 5 * (attempt + 1)
        return min(wait, 60) + 1          # never sleep for hours

    @staticmethod
    def _check_fatal(e):
        """Daily quota: waiting won't help, fail immediately."""
        if isinstance(e, errors.APIError) and e.code == 429:
            s = str(e)
            if "PerDay" in s or "per day" in s.lower():
                raise RuntimeError("Gemini daily quota exhausted. Switch model or wait.") from e

    @staticmethod
    def _retryable(e):
        if isinstance(e, errors.APIError):
            return e.code in (429, 500, 503, 504)
        # timeouts / dropped connections (aiohttp, httpx, asyncio)
        name = type(e).__name__.lower()
        return isinstance(e, (TimeoutError, asyncio.TimeoutError)) or any(
            k in name for k in ("timeout", "disconnect", "connection")
        )

    def generate(self, prompt, schema=None):
        for attempt in range(self.MAX_RETRIES):
            try:
                resp = self.client.models.generate_content(
                    model=self.model_name, contents=prompt, config=self._config(schema)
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
            self._sem = asyncio.Semaphore(3)       # few parallel calls, not 1 global lock
        for attempt in range(self.MAX_RETRIES):
            try:
                async with self._sem:              # held ONLY during the API call
                    resp = await self.client.aio.models.generate_content(
                        model=self.model_name, contents=prompt, config=self._config(schema)
                    )
                return self._parse(resp, schema)
            except Exception as e:
                self._check_fatal(e)
                if not self._retryable(e):
                    raise
                await asyncio.sleep(self._wait_time(e, attempt))   # sleep OUTSIDE semaphore
        raise RuntimeError("Gave up after retries")


GOLDEN_PATH = "goldens/retriever_goldens.json"
JUDGE_MODEL = GeminiJudge()
THRESHOLD = 0.7
NUM_GOLDENS = 15        # raise to 15 once it runs cleanly


def run(retriever):
    # 1. LOAD the golden set
    goldens = load_goldens(GOLDEN_PATH)[:NUM_GOLDENS]

    # 2. RUN THE RETRIEVER on each question
    retrieval_start = time.perf_counter()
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
    print(f"Retrieval time: {time.perf_counter() - retrieval_start:.2f}s")  # once, after loop

    # 3. METRICS (include_reason=False saves one judge call per metric)
    metrics = [
        ContextualRecallMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        ContextualPrecisionMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    ]

    # 4. EVALUATE
    eval_start = time.perf_counter()
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=True, max_concurrent=3),
        hyperparameters={
            "retriever": "reranker",
            "embedding_model": "models/gemini-embedding-2",
            "chunk_size": 1000,
            "chunk_overlap": 150,
            "top_k": 5,
            "judge_model": JUDGE_MODEL.get_model_name(),
            "golden_set": GOLDEN_PATH,
        },
    )
    print(f"DeepEval time: {time.perf_counter() - eval_start:.2f}s")

    return summarize_by_metric(result)


def run_local():
    """Standalone convenience: build the retriever, then run."""
    return run(build_retriever())


if __name__ == "__main__":
    print_summary("retriever", run_local())