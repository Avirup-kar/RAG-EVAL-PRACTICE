
import os
import glob
import json
import random

from dotenv import load_dotenv
from groq import Groq

from deepeval.synthesizer import Synthesizer
from deepeval.models import DeepEvalBaseLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


# --- Custom Groq model for DeepEval ---
class GroqModel(DeepEvalBaseLLM):

    def __init__(self, model_name="openai/gpt-oss-120b"):
        self.model_name = model_name
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    def load_model(self):
        return self.client

    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        return response.choices[0].message.content

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self):
        return self.model_name


# --- Load and clean VTT files ---
def load_chunks():
    texts = []

    for path in glob.glob("data/*.vtt"):
        with open(path, encoding="utf-8") as f:
            lines = [
                ln.strip()
                for ln in f
                if ln.strip()
                and ln.strip() != "WEBVTT"
                and "-->" not in ln
            ]

        texts.append(" ".join(lines))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    return splitter.split_text("\n\n".join(texts))


# --- Generate goldens ---
chunks = load_chunks()

if not chunks:
    raise ValueError("No chunks found in data/*.vtt")

sample = random.sample(chunks, min(15, len(chunks)))
contexts = [[chunk] for chunk in sample]

groq_model = GroqModel(
    model_name="openai/gpt-oss-120b"
)

synthesizer = Synthesizer(model=groq_model)

goldens = synthesizer.generate_goldens_from_contexts(
    contexts=contexts,
    include_expected_output=True,
    max_goldens_per_context=1
)


# --- Convert to your schema ---
rows = []

for i, g in enumerate(goldens, 1):
    rows.append({
        "id": f"g{i:03d}",
        "query": g.input,
        "ideal_answer": g.expected_output,
        "source": "TODO-verify"
    })

os.makedirs("goldens", exist_ok=True)

output_path = "goldens/retriever_deepeval_goldens.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2, ensure_ascii=False)

print(f"Wrote {len(rows)} DRAFT goldens -> {output_path}")
print("REVIEW EVERY GOLDEN before using it.")
