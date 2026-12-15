
"""
Operational Evaluation: LLM Generation Cost

Measures actual token usage from Groq and estimates the
generation cost per RAG query.

Model: openai/gpt-oss-120b
"""

# ============================================================
# 1. IMPORTS & ENV
# ============================================================

from dotenv import load_dotenv

load_dotenv()

from src.rag_pipeline import RagPipeline
from src.generator import prompt, llm


# Stop before StrOutputParser() so AIMessage usage metadata survives.
measured_chain = prompt | llm


# ============================================================
# 2. CONFIGURATION
# ============================================================

MODEL_NAME = "openai/gpt-oss-120b"

QUESTIONS = [
    "What is the difference between reference-based and reference-free evals?",
    "Explain what faithfulness measures in a RAG pipeline.",
    "How does the G-Eval metric assign a score?",
    "What is MMLU and why is contamination a problem?",
]

REPEATS = 3

# Groq GPT-OSS-120B pricing (USD per 1M tokens)
PRICE_INPUT_PER_1M = 0.33
PRICE_CACHED_INPUT_PER_1M = 0.165
PRICE_OUTPUT_PER_1M = 0.71

# Business projection
QUERIES_PER_DAY = 2000
USD_TO_INR = 88.0  # Approximate exchange rate

# Cost budget per query
COST_BUDGET_PER_QUERY_USD = 0.0015


# ============================================================
# 3. TOKEN MEASUREMENT
# ============================================================

def measure_tokens(pipeline, question):

    # Retrieve actual documents
    docs = pipeline.retriever.invoke(question)

    context_text = "\n\n".join(
        doc.page_content for doc in docs
    )

    # Run the exact prompt and LLM
    msg = measured_chain.invoke({
        "question": question,
        "context": context_text
    })

    # --------------------------------------------------------
    # Extract token usage safely
    # --------------------------------------------------------

    usage = msg.usage_metadata or {}

    raw_usage = (
        msg.response_metadata.get("token_usage") or {}
    )

    # Input tokens
    input_tokens = (
        usage.get("input_tokens")
        or raw_usage.get("prompt_tokens")
        or 0
    )

    # Output tokens
    output_tokens = (
        usage.get("output_tokens")
        or raw_usage.get("completion_tokens")
        or 0
    )

    # Cached token details
    details = (
        usage.get("input_token_details") or {}
    )

    prompt_details = (
        raw_usage.get("prompt_tokens_details") or {}
    )

    cached_tokens = (
        details.get("cache_read")
        or prompt_details.get("cached_tokens")
        or 0
    )

    # Check if token usage was returned
    if input_tokens == 0 and output_tokens == 0:
        print("\nDEBUG: Token usage unavailable")
        print("Usage metadata:", msg.usage_metadata)
        print("Response metadata:", msg.response_metadata)

        raise RuntimeError(
            "Could not extract token usage from Groq response."
        )

    return {
        "input": input_tokens,
        "output": output_tokens,
        "cached": cached_tokens,
    }


# ============================================================
# 4. COST CALCULATION
# ============================================================

def cost_usd(input_tokens, output_tokens, cached_tokens):

    # Ensure cached tokens never exceed total input tokens
    cached_tokens = min(cached_tokens, input_tokens)

    uncached_input = input_tokens - cached_tokens

    input_cost = (
        uncached_input / 1_000_000
    ) * PRICE_INPUT_PER_1M

    cached_cost = (
        cached_tokens / 1_000_000
    ) * PRICE_CACHED_INPUT_PER_1M

    output_cost = (
        output_tokens / 1_000_000
    ) * PRICE_OUTPUT_PER_1M

    total_cost = (
        input_cost + cached_cost + output_cost
    )

    return {
        "input": input_cost,
        "cached": cached_cost,
        "output": output_cost,
        "total": total_cost,
    }


# ============================================================
# 5. BENCHMARK LOOP
# ============================================================

def benchmark(pipeline):

    rows = []

    print("\nStarting cost evaluation...")
    print(f"Model: {MODEL_NAME}")
    print(f"Questions: {len(QUESTIONS)}")
    print(f"Repeats: {REPEATS}")
    print(f"Total calls: {len(QUESTIONS) * REPEATS}")

    for question_index, question in enumerate(QUESTIONS, start=1):

        print("\n" + "-" * 65)
        print(f"Question {question_index}: {question}")

        for run in range(1, REPEATS + 1):

            tok = measure_tokens(pipeline, question)

            cost = cost_usd(
                tok["input"],
                tok["output"],
                tok["cached"]
            )

            row = {
                **tok,
                **{
                    f"cost_{key}": value
                    for key, value in cost.items()
                }
            }

            rows.append(row)

            print(
                f"Run {run}/{REPEATS} | "
                f"Input: {tok['input']} | "
                f"Output: {tok['output']} | "
                f"Cached: {tok['cached']} | "
                f"Cost: ${cost['total']:.8f}"
            )

    return rows


# ============================================================
# 6. AGGREGATION
# ============================================================

def avg(rows, key):

    return sum(
        row[key] for row in rows
    ) / len(rows)


# ============================================================
# 7. REPORT
# ============================================================

def report(rows):

    if not rows:
        print("No benchmark results available.")
        return

    n = len(rows)

    # Average token usage
    avg_in = avg(rows, "input")
    avg_out = avg(rows, "output")
    avg_cached = avg(rows, "cached")

    # Average cost
    avg_cost = avg(rows, "cost_total")

    min_cost = min(
        row["cost_total"] for row in rows
    )

    max_cost = max(
        row["cost_total"] for row in rows
    )

    # Cost breakdown
    avg_cost_in = (
        avg(rows, "cost_input")
        + avg(rows, "cost_cached")
    )

    avg_cost_out = avg(rows, "cost_output")

    out_share = (
        100 * avg_cost_out / avg_cost
        if avg_cost > 0 else 0
    )

    # --------------------------------------------------------
    # Main report
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print(f"COST EVALUATION: {MODEL_NAME}")
    print("=" * 70)

    print(f"Samples                  : {n}")

    print("-" * 70)

    print(f"Average input tokens     : {avg_in:.0f}")
    print(f"Average cached tokens    : {avg_cached:.0f}")
    print(f"Average output tokens    : {avg_out:.0f}")

    print("-" * 70)

    print(f"Input price / 1M         : ${PRICE_INPUT_PER_1M}")
    print(f"Cached input / 1M        : ${PRICE_CACHED_INPUT_PER_1M}")
    print(f"Output price / 1M        : ${PRICE_OUTPUT_PER_1M}")

    print("-" * 70)

    print(
        f"Average cost / query     : "
        f"${avg_cost:.8f} "
        f"(Rs {avg_cost * USD_TO_INR:.6f})"
    )

    print(
        f"Minimum cost             : ${min_cost:.8f}"
    )

    print(
        f"Maximum cost             : ${max_cost:.8f}"
    )

    print(
        f"Input cost               : ${avg_cost_in:.8f}"
    )

    print(
        f"Output cost              : ${avg_cost_out:.8f}"
    )

    print(
        f"Input vs Output          : "
        f"{100 - out_share:.1f}% / {out_share:.1f}%"
    )

    # --------------------------------------------------------
    # Business projection
    # --------------------------------------------------------

    daily = avg_cost * QUERIES_PER_DAY
    monthly = daily * 30

    print("\n" + "=" * 70)
    print("BUSINESS COST PROJECTION")
    print("=" * 70)

    print(f"Queries per day          : {QUERIES_PER_DAY}")

    print(
        f"Daily cost               : "
        f"${daily:.4f} "
        f"(Rs {daily * USD_TO_INR:.2f})"
    )

    print(
        f"Monthly cost             : "
        f"${monthly:.4f} "
        f"(Rs {monthly * USD_TO_INR:.2f})"
    )

    # --------------------------------------------------------
    # Budget verdict
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("COST BUDGET EVALUATION")
    print("=" * 70)

    verdict = (
        "PASS"
        if avg_cost <= COST_BUDGET_PER_QUERY_USD
        else "FAIL"
    )

    print(
        f"Budget per query         : "
        f"${COST_BUDGET_PER_QUERY_USD:.8f}"
    )

    print(
        f"Actual average cost      : "
        f"${avg_cost:.8f}"
    )

    print(f"Verdict                  : [{verdict}]")

    print("=" * 70)

    print(
        "\nNote: This measures LLM generation cost only. "
        "Embedding, reranking, database, and hosting costs "
        "are not included."
    )


# ============================================================
# 8. ENTRYPOINT
# ============================================================

def main():

    print("Initializing RAG pipeline...")

    pipeline = RagPipeline()

    rows = benchmark(pipeline)

    report(rows)


if __name__ == "__main__":
    main()
