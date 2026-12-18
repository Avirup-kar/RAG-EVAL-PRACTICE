# RAG Evaluation Practice

A practical project for evaluating Retrieval-Augmented Generation (RAG) systems.

## Overview

This repository provides a simple workspace for testing how well a RAG pipeline retrieves relevant context and generates accurate answers. It can be used to experiment with retrieval quality, answer quality, and evaluation datasets.

## Goals

- Measure retrieval relevance and coverage
- Evaluate answer correctness and factuality
- Compare different embedding, retrieval, and generation configurations
- Track evaluation results across experiments

## Evaluation Areas

### Retrieval

- Precision and recall
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG)
- Retrieved context relevance

### Generation

- Answer correctness
- Factual consistency
- Relevance to the user query
- Completeness and clarity

## Suggested Workflow

1. Prepare a set of test questions and expected answers.
2. Add or identify the relevant source documents.
3. Run queries through the RAG pipeline.
4. Record retrieved chunks and generated answers.
5. Score retrieval and generation results.
6. Compare configurations and improve the pipeline.

## Example Evaluation Record

```json
{
  "question": "What is RAG?",
  "expected_answer": "RAG combines information retrieval with text generation.",
  "retrieved_context": [],
  "generated_answer": "",
  "retrieval_score": 0,
  "answer_score": 0
}
```

## Getting Started

Add your documents, questions, evaluation scripts, and RAG configuration to this repository. Use a consistent dataset and scoring method so that results can be compared reliably.

## Notes

Keep evaluation data separate from production data, document every experiment, and avoid using the same examples for both tuning and final testing.
