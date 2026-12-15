"""
Operational eval: LATENCY (with time-to-first-token).

Deterministic measurement, no golden dataset and no LLM judge: run the pipeline
N times, collect a distribution, and report percentiles against a budget (SLO).

Two numbers matter:
  - END-TO-END total : how long until the FULL answer is ready
  - TTFT (perceived) : how long until the user sees the FIRST token

IMPORTANT (rate limits): the Groq free tier allows about 8,000 tokens per minute,
and one RAG question uses roughly 2,500 to 3,500 tokens. Firing questions back to
back makes the client silently wait for the limit to reset, which inflates latency
by 10+ seconds. This script sleeps between runs (outside the timer) so it measures
the pipeline, not the rate limiter.
"""

# ============================================================
# 1. IMPORTS & ENV
# ============================================================
import math
import time

from dotenv import load_dotenv

from src.rag_pipeline import RagPipeline
from src.generator import generate, generate_stream

load_dotenv()

# ============================================================
# 2. CONFIG
# ============================================================
QUESTIONS = [
    "What is the difference between reference-based and reference-free evals?",
    "Explain what faithfulness measures in a RAG pipeline.",
    "How does the G-Eval metric assign a score?",
    "What is MMLU and why is contamination a problem?",
]

REPEATS = 2            # measured runs PER question -> samples = len(QUESTIONS) * REPEATS
WARMUP_RUNS = 2        # throwaway calls before measuring (cold start)

# Pause after every run, NOT included in any timing. At ~3,000 tokens per
# question, 25 s keeps you near 7,000 tokens/min, under an 8,000 limit.
COOLDOWN_S = 25

MEASURE_TTFT = True    # stream generation and clock time-to-first-token
STAGE_LEVEL = True     # split retrieval vs generation (used when MEASURE_TTFT is off)

# SLOs / budgets. Realistic for a ~1,500 character answer from a large reasoning model.
SLO_P95_MS = 3000        # end-to-end: full answer p95 under 3s
SLO_TTFT_P95_MS = 1200   # perceived: first visible token p95 under 1.2s

# A run counts as "suspiciously slow" if its total is this many times the median.
# Many of these in a row usually means rate limiting, not a slow pipeline.
OUTLIER_FACTOR = 2.5


# ============================================================
# 3. PIPELINE ADAPTERS
# ============================================================
def run_end_to_end(pipeline, question):
    result = pipeline.invoke(question)
    return result["answer"]


def run_stages(pipeline, question):
    t0 = time.perf_counter()
    docs = pipeline.retriever.invoke(question)
    context = [doc.page_content for doc in docs]
    t1 = time.perf_counter()
    answer = generate(question, context)
    t2 = time.perf_counter()
    return answer, {"retrieval": (t1 - t0) * 1000, "generation": (t2 - t1) * 1000}


def run_stages_streaming(pipeline, question):
    t0 = time.perf_counter()
    docs = pipeline.retriever.invoke(question)
    context = [doc.page_content for doc in docs]
    t1 = time.perf_counter()

    first_token_t = None
    pieces = []
    for piece in generate_stream(question, context):
        if first_token_t is None:
            first_token_t = time.perf_counter()   # first non-empty chunk
        pieces.append(piece)
    t2 = time.perf_counter()

    answer = "".join(pieces)
    ttft_ms = (first_token_t - t0) * 1000 if first_token_t else float("nan")
    return answer, {
        "retrieval": (t1 - t0) * 1000,
        "generation": (t2 - t1) * 1000,
        "ttft": ttft_ms,
    }


# ============================================================
# 4. PERCENTILE HELPER
# ============================================================
def percentile(values, p):
    values = [v for v in values if not math.isnan(v)]
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return s[int(k)]
    return s[lo] * (hi - k) + s[hi] * (k - lo)


# ============================================================
# 5. BENCHMARK LOOP
# ============================================================
def cooldown(label=""):
    if COOLDOWN_S > 0:
        print(f"  cooling down {COOLDOWN_S}s {label}".rstrip())
        time.sleep(COOLDOWN_S)


def benchmark(pipeline):
    # --- 5a. Warmup: run and DISCARD ---
    print(f"Warming up ({WARMUP_RUNS} runs, discarded)...")
    for i in range(WARMUP_RUNS):
        run_end_to_end(pipeline, QUESTIONS[i % len(QUESTIONS)])
        cooldown("(warmup)")

    total_ms, retrieval_ms, generation_ms, ttft_ms = [], [], [], []
    answer_lengths = []

    total_runs = len(QUESTIONS) * REPEATS
    done = 0

    # --- 5b. Measured runs ---
    print(f"Measuring {total_runs} runs...")
    for question in QUESTIONS:
        for _ in range(REPEATS):
            start = time.perf_counter()
            if MEASURE_TTFT:
                answer, stage = run_stages_streaming(pipeline, question)
                retrieval_ms.append(stage["retrieval"])
                generation_ms.append(stage["generation"])
                ttft_ms.append(stage["ttft"])
            elif STAGE_LEVEL:
                answer, stage = run_stages(pipeline, question)
                retrieval_ms.append(stage["retrieval"])
                generation_ms.append(stage["generation"])
            else:
                answer = run_end_to_end(pipeline, question)
            elapsed_ms = (time.perf_counter() - start) * 1000

            total_ms.append(elapsed_ms)
            answer_lengths.append(len(answer or ""))

            done += 1
            print(f"  run {done}/{total_runs}: {elapsed_ms / 1000:.1f}s")

            # Sleep OUTSIDE the timer so it never counts as latency.
            if done < total_runs:
                cooldown()

    return {
        "total": total_ms,
        "retrieval": retrieval_ms,
        "generation": generation_ms,
        "ttft": ttft_ms,
        "answer_len": answer_lengths,
    }


# ============================================================
# 6. AGGREGATE + REPORT
# ============================================================
def summarize(samples):
    clean = [s for s in samples if not math.isnan(s)]
    if not clean:
        nan = float("nan")
        return {"n": 0, "mean": nan, "p50": nan, "p95": nan,
                "p99": nan, "min": nan, "max": nan}
    return {
        "n": len(clean),
        "mean": sum(clean) / len(clean),
        "p50": percentile(clean, 50),
        "p95": percentile(clean, 95),
        "p99": percentile(clean, 99),
        "min": min(clean),
        "max": max(clean),
    }


def print_row(label, s):
    print(f"{label:<12} | n={s['n']:<3} "
          f"mean={s['mean']:7.1f}  p50={s['p50']:7.1f}  "
          f"p95={s['p95']:7.1f}  p99={s['p99']:7.1f}  "
          f"min={s['min']:7.1f}  max={s['max']:7.1f}")


def slo_line(label, p95, budget):
    verdict = "PASS" if p95 <= budget else "FAIL"
    print(f"SLO: {label:<24} p95 <= {budget:>5} ms  ->  p95 = {p95:7.0f} ms   [{verdict}]")


def report(results):
    print("\n" + "=" * 78)
    print("LATENCY (milliseconds)")
    print("=" * 78)
    print(f"{'stage':<12} | {'samples':<5} {'mean':>11} {'p50':>11} "
          f"{'p95':>11} {'p99':>11} {'min':>11} {'max':>11}")
    print("-" * 78)

    total = summarize(results["total"])
    print_row("end-to-end", total)
    if results["ttft"]:
        print_row("ttft", summarize(results["ttft"]))
    if results["retrieval"]:
        print_row("retrieval", summarize(results["retrieval"]))
        print_row("generation", summarize(results["generation"]))

    avg_len = sum(results["answer_len"]) / max(len(results["answer_len"]), 1)
    print("-" * 78)
    print(f"avg answer length: {avg_len:.0f} chars "
          f"(latency scales with output length)")

    # --- Rate-limit hint: many slow outliers relative to the median ---
    median = total["p50"]
    outliers = [t for t in results["total"] if t > OUTLIER_FACTOR * median]
    if outliers:
        print(f"WARNING: {len(outliers)}/{len(results['total'])} runs took more than "
              f"{OUTLIER_FACTOR}x the median. This usually means rate limiting; "
              f"try a larger COOLDOWN_S.")

    print("=" * 78)
    slo_line("full answer", total["p95"], SLO_P95_MS)
    if results["ttft"]:
        slo_line("first token (perceived)", summarize(results["ttft"])["p95"], SLO_TTFT_P95_MS)
    print("=" * 78)


# ============================================================
# 7. ENTRYPOINT
# ============================================================
def main():
    t = time.perf_counter()
    pipeline = RagPipeline()
    print(f"Pipeline loaded in {time.perf_counter() - t:.1f}s (one-time, not counted)")

    results = benchmark(pipeline)
    report(results)


if __name__ == "__main__":
    main()