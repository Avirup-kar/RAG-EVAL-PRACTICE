import os
import json
from dotenv import load_dotenv
from groq import Groq, AsyncGroq
from pydantic import BaseModel

from deepeval import evaluate
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric

load_dotenv()


class GroqJudge(DeepEvalBaseLLM):
    def __init__(self, model_name: str = "openai/gpt-oss-120b"):
        self.model_name = model_name
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.async_client = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))

    def load_model(self):
        return self.client

    def _build_messages(self, prompt: str, schema: BaseModel | None):
        if schema is None:
            return [{"role": "user", "content": prompt}], None
        # Groq's JSON mode needs the word "JSON" in the prompt
        system = (
            "Respond ONLY with valid JSON matching this schema:\n"
            f"{json.dumps(schema.model_json_schema())}"
        )
        return (
            [{"role": "system", "content": system},
             {"role": "user", "content": prompt}],
            {"type": "json_object"},
        )

    def generate(self, prompt: str, schema: BaseModel | None = None):
        messages, fmt = self._build_messages(prompt, schema)
        kwargs = {"response_format": fmt} if fmt else {}
        resp = self.client.chat.completions.create(
            model=self.model_name, messages=messages, temperature=0, **kwargs
        )
        text = resp.choices[0].message.content
        return schema(**json.loads(text)) if schema else text

    async def a_generate(self, prompt: str, schema: BaseModel | None = None):
        messages, fmt = self._build_messages(prompt, schema)
        kwargs = {"response_format": fmt} if fmt else {}
        resp = await self.async_client.chat.completions.create(
            model=self.model_name, messages=messages, temperature=0, **kwargs
        )
        text = resp.choices[0].message.content
        return schema(**json.loads(text)) if schema else text

    def get_model_name(self):
        return self.model_name


# --- Test cases ---
case_1 = LLMTestCase(
    input="What is the capital of France?",
    actual_output="The capital of France is Paris.",
)
case_2 = LLMTestCase(
    input="What is the capital of France?",
    actual_output="France is a beautiful country famous for its food and wine.",
)

# --- Metric judged by Groq ---
metric = AnswerRelevancyMetric(
    threshold=0.7,
    model=GroqJudge(),
    include_reason=True,
)

evaluate(test_cases=[case_1, case_2], metrics=[metric])