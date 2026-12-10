# eval_retriever.py
import json
import os, re, json, time, asyncio

from deepeval.models import DeepEvalBaseLLM
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric
from google import genai
from google.genai import types, errors

from src.retriever import build_retriever
from evals.harness import load_goldens, summarize_by_metric, print_summary
from src.reranker import RerankingRetriever

load_dotenv()

class GeminiJudge(DeepEvalBaseLLM):
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv("JUDGE_MODEL", "gemini-3.1-flash-lite")
        self.client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
        self._lock = None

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
        return (float(m.group(1)) if m else 5 * (attempt + 1)) + 1

    def generate(self, prompt, schema=None):
        for attempt in range(10):
            try:
                resp = self.client.models.generate_content(
                    model=self.model_name, contents=prompt, config=self._config(schema)
                )
                return self._parse(resp, schema)
            except errors.APIError as e:
                if e.code != 429:
                    raise
                time.sleep(self._wait_time(e, attempt))
        raise RuntimeError("Rate limit: gave up after 10 retries")

    async def a_generate(self, prompt, schema=None):
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            for attempt in range(10):
                try:
                    resp = await self.client.aio.models.generate_content(
                        model=self.model_name, contents=prompt, config=self._config(schema)
                    )
                    return self._parse(resp, schema)
                except errors.APIError as e:
                    if e.code != 429:
                        raise
                    await asyncio.sleep(self._wait_time(e, attempt))
        raise RuntimeError("Rate limit: gave up after 10 retries")

GOLDEN_PATH = "goldens/retriever_goldens.json"
JUDGE_MODEL = GeminiJudge()   # NOTE: differs from the other evals (gpt-4o-mini)
THRESHOLD = 0.7


def run(retriever):
    # 1. LOAD the golden set --- the fixed, human-authored truth
    goldens = load_goldens(GOLDEN_PATH)[:5]
    
    retrieval_start = time.perf_counter()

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
        
        print(
            f"Retrieval time: "
            f"{time.perf_counter() - retrieval_start:.2f}s"
        )

    # 3. THE METRICS --- recall (did we miss?) and precision (ranked well?)
    metrics = [
        ContextualRecallMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        ContextualPrecisionMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    ]

    eval_start = time.perf_counter()
    
    # 4. EVALUATE --- every metric on every case, batched + parallel, printed report.
    #    hyperparameters travel with the run so the report is tagged with the config.
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        hyperparameters={
            "retriever": "reranker",          # vs "reranked" when you swap it in
            "embedding_model": "gemini-embedding-001",
            "chunk_size": 1000,
            "chunk_overlap": 150,
            "top_k": 5,
            "judge_model": JUDGE_MODEL.get_model_name(),
            "golden_set": GOLDEN_PATH,
        },
    )
    
    print(
        f"DeepEval time: "
        f"{time.perf_counter() - eval_start:.2f}s"
    )
    
    return summarize_by_metric(result)


def run_local():
    """Standalone convenience: build the retriever, then run."""
    return run(RerankingRetriever())


if __name__ == "__main__":
    print_summary("retriever", run_local())