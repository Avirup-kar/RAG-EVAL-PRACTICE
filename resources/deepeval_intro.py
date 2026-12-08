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
        key = os.getenv("GROQ_API_KEY")
        self.client, self.async_client = Groq(api_key=key), AsyncGroq(api_key=key)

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
    def _parse(resp, schema):
        text = resp.choices[0].message.content
        return schema(**json.loads(text)) if schema else text

    def generate(self, prompt, schema=None):
        return self._parse(self.client.chat.completions.create(**self._args(prompt, schema)), schema)

    async def a_generate(self, prompt, schema=None):
        return self._parse(await self.async_client.chat.completions.create(**self._args(prompt, schema)), schema)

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