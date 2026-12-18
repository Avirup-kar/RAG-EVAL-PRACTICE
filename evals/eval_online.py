
import os
import json
import time
import asyncio
import hashlib
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

import langsmith as ls
from langsmith import Client

from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()

# LangSmith agent environment
AGENT_ID = os.getenv("LANGSMITH_AGENT_ID", "cx-doubt-solver")
AGENT_ENVIRONMENT = os.getenv("LANGSMITH_AGENT_ENVIRONMENT", "local")

# Gemini judge
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-3.1-flash-lite")

# Evaluation settings
THRESHOLD = float(os.getenv("TRIAD_THRESHOLD", "0.7"))
SAMPLE_RATE = float(os.getenv("TRIAD_SAMPLE_RATE", "1"))
POLL_SECONDS = int(os.getenv("TRIAD_POLL_SECONDS", "60"))

# Gemini retry settings
MAX_RETRIES = 8
INITIAL_RETRY_DELAY = 5
MAX_RETRY_DELAY = 120

# Limit concurrent async Gemini calls
GEMINI_SEMAPHORE = asyncio.Semaphore(3)


# ============================================================
# VALIDATION
# ============================================================

if not GOOGLE_API_KEY:
    raise RuntimeError("GOOGLE_API_KEY is missing from your .env file.")

if not AGENT_ID:
    raise RuntimeError("LANGSMITH_AGENT_ID is missing from your .env file.")

if not 0 <= SAMPLE_RATE <= 1:
    raise ValueError("TRIAD_SAMPLE_RATE must be between 0 and 1.")


# ============================================================
# LANGSMITH CLIENT
# ============================================================

client = Client()


# ============================================================
# GEMINI JUDGE
# ============================================================

class GeminiJudge(DeepEvalBaseLLM):
    """
    Gemini model wrapper for DeepEval.

    Supports:
    - Synchronous generation
    - Asynchronous generation
    - JSON responses
    - Retry handling for temporary API errors
    """

    def __init__(self, model_name: str, api_key: str):
        self.model_name = model_name
        self.genai_client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=60000),
        )

    def load_model(self):
        return self.genai_client

    def get_model_name(self):
        return self.model_name

    @staticmethod
    def _is_retryable(error: Exception) -> bool:
        message = str(error).lower()

        retryable_terms = (
            "429",
            "500",
            "502",
            "503",
            "504",
            "resource_exhausted",
            "unavailable",
            "deadline",
            "timeout",
            "temporarily",
        )

        return any(term in message for term in retryable_terms)

    @staticmethod
    def _is_daily_quota_error(error: Exception) -> bool:
        message = str(error).lower()

        return (
            "daily" in message
            or "per day" in message
            or "quota exceeded" in message
        )

    def _generate(self, prompt: str, schema=None) -> str:
        config_kwargs = {
            "temperature": 0,
        }

        if schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = schema

        config = types.GenerateContentConfig(**config_kwargs)

        delay = INITIAL_RETRY_DELAY

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self.genai_client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )

                if not response.text:
                    raise RuntimeError("Gemini returned an empty response.")

                return response.text

            except Exception as error:
                if self._is_daily_quota_error(error):
                    raise RuntimeError(
                        "Gemini daily quota appears to be exhausted. "
                        "Check your Gemini API quota or billing."
                    ) from error

                if not self._is_retryable(error):
                    raise

                if attempt == MAX_RETRIES:
                    raise

                print(
                    f"[Gemini] retry {attempt}/{MAX_RETRIES} "
                    f"after error: {error}"
                )

                time.sleep(delay)
                delay = min(delay * 2, MAX_RETRY_DELAY)

        raise RuntimeError("Gemini generation failed.")

    async def _agenerate(self, prompt: str, schema=None) -> str:
        async with GEMINI_SEMAPHORE:
            return await asyncio.to_thread(
                self._generate,
                prompt,
                schema,
            )

    def generate(self, prompt: str, schema=None) -> str:
        return self._generate(prompt, schema)

    async def a_generate(self, prompt: str, schema=None) -> str:
        return await self._agenerate(prompt, schema)


judge = GeminiJudge(
    model_name=JUDGE_MODEL,
    api_key=GOOGLE_API_KEY,
)


# ============================================================
# HELPERS
# ============================================================

def normalize_text(value) -> str:
    """Convert LangSmith input/output values into readable text."""

    if value is None:
        return ""

    if isinstance(value, str):
        return value

    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)

    return str(value)


def extract_query(inputs: dict) -> str:
    """Extract the user's question from the run inputs."""

    if not isinstance(inputs, dict):
        return ""

    for key in ("query", "question", "input", "user_input"):
        value = inputs.get(key)

        if value is not None:
            return normalize_text(value)

    return ""


def extract_answer(outputs: dict) -> str:
    """Extract the generated answer from the run outputs."""

    if not isinstance(outputs, dict):
        return ""

    for key in ("answer", "response", "output", "result"):
        value = outputs.get(key)

        if value is not None:
            return normalize_text(value)

    return ""


def extract_context(outputs: dict) -> list[str]:
    """
    Extract retrieved context from the run outputs.

    Supports a string, a list of strings, or a list of dictionaries.
    """

    if not isinstance(outputs, dict):
        return []

    raw_context = outputs.get("context")

    if raw_context is None:
        raw_context = outputs.get("retrieved_context")

    if raw_context is None:
        raw_context = outputs.get("contexts")

    if raw_context is None:
        return []

    if isinstance(raw_context, str):
        return [raw_context] if raw_context.strip() else []

    if isinstance(raw_context, list):
        result = []

        for item in raw_context:
            if isinstance(item, str):
                text = item
            elif isinstance(item, dict):
                text = (
                    item.get("page_content")
                    or item.get("content")
                    or item.get("text")
                    or normalize_text(item)
                )
            else:
                text = normalize_text(item)

            if text.strip():
                result.append(text)

        return result

    return [normalize_text(raw_context)]


# ============================================================
# DETERMINISTIC SAMPLING
# ============================================================

def should_sample(run) -> bool:
    """
    Deterministic sampling.

    The same run will always receive the same sampling decision.
    """

    if SAMPLE_RATE >= 1:
        return True

    if SAMPLE_RATE <= 0:
        return False

    run_id = str(run.id)

    digest = hashlib.md5(run_id.encode()).hexdigest()
    sample_value = int(digest[:8], 16) / 0xFFFFFFFF

    return sample_value < SAMPLE_RATE


# ============================================================
# FEEDBACK DEDUPLICATION
# ============================================================

def existing_feedback_keys(run_id) -> set[str]:
    """Return feedback keys already attached to this run."""

    try:
        feedback_items = client.list_feedback(run_ids=[run_id])

        return {
            item.key
            for item in feedback_items
            if getattr(item, "key", None)
        }

    except Exception as error:
        print(
            f"[LangSmith] Could not read feedback for "
            f"{run_id}: {error}"
        )
        return set()


# ============================================================
# LANGSMITH AGENT RESOLUTION + TRACE QUERY
# ============================================================

async def fetch_recent_runs():
    """
    Resolve the LangSmith agent environment and fetch its root runs.

    The agent ID is not the display name shown in the UI.
    The environment is LOCAL, DEVELOPMENT, STAGING, or PRODUCTION.
    """

    print(
        f"[LangSmith] resolving agent: {AGENT_ID} "
        f"(environment: {AGENT_ENVIRONMENT})"
    )

    address = ls.agent_address(
        AGENT_ID,
        AGENT_ENVIRONMENT,
    )

    resolved = await client.sessions.resolve(**address)

    project_id = str(resolved.session_id)

    print(f"[LangSmith] resolved trace-storage ID: {project_id}")

    runs = []

    async for run in client.runs.query(
        project_ids=[project_id],
        is_root=True,
        run_type="CHAIN",
        selects=[
            "ID",
            "INPUTS",
            "OUTPUTS",
        ],
        page_size=100,
    ):
        runs.append(run)

    return runs


# ============================================================
# RAG TRIAD EVALUATION
# ============================================================

def evaluate_run(run):
    """Evaluate one LangSmith root run using the RAG triad."""

    inputs = run.inputs or {}
    outputs = run.outputs or {}

    query = extract_query(inputs)
    answer = extract_answer(outputs)
    context = extract_context(outputs)

    if not query:
        print(f"[skip] {run.id}: query not found")
        return

    if not answer:
        print(f"[skip] {run.id}: answer not found")
        return

    if not context:
        print(f"[skip] {run.id}: retrieval context not found")
        return

    test_case = LLMTestCase(
        input=query,
        actual_output=answer,
        retrieval_context=context,
    )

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
        ContextualRelevancyMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
        ),
    ]

    print(f"\n[eval] Run ID: {run.id}")
    print(f"[eval] Query: {query[:120]}")

    already_scored = existing_feedback_keys(run.id)

    for metric in metrics:
        metric_key = metric.__class__.__name__

        # Use stable, dashboard-friendly feedback keys.
        feedback_key = {
            "FaithfulnessMetric": "faithfulness",
            "AnswerRelevancyMetric": "answer_relevancy",
            "ContextualRelevancyMetric": "contextual_relevancy",
        }.get(metric_key, metric_key.lower())

        if feedback_key in already_scored:
            print(f"[skip] {feedback_key}: already scored")
            continue

        try:
            metric.measure(test_case)

            score = float(metric.score or 0)
            reason = metric.reason or ""

            client.create_feedback(
                run_id=run.id,
                key=feedback_key,
                score=score,
                comment=reason,
            )

            print(
                f"[scored] {feedback_key}: "
                f"{score:.3f} "
                f"({'PASS' if score >= THRESHOLD else 'FAIL'})"
            )

            if reason:
                print(f"         Reason: {reason}")

        except Exception as error:
            print(
                f"[metric error] {feedback_key} "
                f"for run {run.id}: {error}"
            )


# ============================================================
# ONE SCORING PASS
# ============================================================

async def score_recent_traces():
    print("\n" + "=" * 65)
    print("[online eval] starting scoring pass")
    print("=" * 65)

    runs = await fetch_recent_runs()

    print(f"[LangSmith] fetched {len(runs)} root runs")

    if not runs:
        print("[online eval] no runs found")
        return

    scored_count = 0
    skipped_count = 0

    for run in runs:

        if not should_sample(run):
            skipped_count += 1
            continue

        try:
            evaluate_run(run)
            scored_count += 1

        except Exception as error:
            print(
                f"[run error] {run.id}: {error}"
            )

    print("\n" + "-" * 65)
    print("[online eval] scoring pass completed")
    print(f"Runs fetched : {len(runs)}")
    print(f"Sampled      : {scored_count}")
    print(f"Not sampled  : {skipped_count}")
    print("-" * 65)


# ============================================================
# CONTINUOUS WORKER
# ============================================================

async def main():
    print("\n" + "=" * 65)
    print("ONLINE RAG TRIAD EVALUATION WORKER")
    print("=" * 65)
    print(f"Agent ID       : {AGENT_ID}")
    print(f"Environment    : {AGENT_ENVIRONMENT}")
    print(f"Judge model    : {JUDGE_MODEL}")
    print(f"Threshold      : {THRESHOLD}")
    print(f"Sample rate    : {SAMPLE_RATE}")
    print(f"Poll interval  : {POLL_SECONDS}s")
    print("=" * 65)

    while True:
        try:
            await score_recent_traces()

        except KeyboardInterrupt:
            print("\n[online eval] worker stopped")
            break

        except Exception as error:
            print(f"\n[online eval] worker error: {error}")

        print(
            f"\n[online eval] next pass in {POLL_SECONDS}s..."
        )

        await asyncio.sleep(POLL_SECONDS)


if __name__ == "__main__":
    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        print("\n[online eval] worker stopped")
