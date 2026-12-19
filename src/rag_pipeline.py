import groq, os
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from src.reranker import RerankingRetriever
from src.generator import generate
from langsmith import traceable
from langchain_groq import ChatGroq
import time


import os
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langsmith import traceable


# ==========================================
# QUERY REWRITER OUTPUT
# ==========================================

class QueryRewrite(BaseModel):
    needs_rewriting: bool = Field(
        description="True only if the original query needs improvement."
    )

    rewritten_query: str = Field(
        description="The improved search query, or the original query if no rewriting is needed."
    )


# ==========================================
# QUERY REWRITER
# ==========================================

class GroqQueryRewriter:

    def __init__(self):

        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0,
            api_key=os.getenv("GROQ_API_KEY")
        )

        self.structured_llm = self.llm.with_structured_output(
            QueryRewrite
        )

        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
                You are an expert query optimization system for a RAG application.

                Your job is to analyze the user's query and make it
                suitable for semantic document retrieval.

                RULES:

                1. If the query is already clear, specific, and meaningful,
                   DO NOT rewrite it.

                2. If the query is vague, incomplete, conversational,
                   contains unnecessary words, or has unclear references,
                   rewrite it.

                3. Preserve the original meaning and intent.

                4. Do not answer the user's question.

                5. Do not introduce information that the user did not provide.

                6. Expand abbreviations only when their meaning is clear.

                7. Remove unnecessary conversational expressions.

                8. Make the rewritten query self-contained and retrieval-friendly.

                9. If the user asks a follow-up question and the necessary
                   previous context is unavailable, do not invent that context.

                10. Return the original query if rewriting is unnecessary.

                Your goal is better document retrieval, NOT changing the
                user's question.
                """
            ),
            (
                "human",
                "User query: {query}"
            )
        ])

        self.chain = self.prompt | self.structured_llm

    @traceable(run_type="chain", name="GroqQueryRewriter")
    def invoke(self, query: str) -> str:

        result = self.chain.invoke({
            "query": query
        })

        if result.needs_rewriting:
            return result.rewritten_query.strip()

        return query


# ==========================================
# RAG PIPELINE
# ==========================================

class RagPipeline:

    def __init__(self, fetch_k=10, top_k=5):

        self.retriever = RerankingRetriever(
            fetch_k=fetch_k,
            top_k=top_k
        )

        self.query_rewriter = GroqQueryRewriter()

    @traceable(run_type="chain", name="RagPipeline")
    def invoke(self, query: str) -> dict:

        # 1. QUERY REWRITING
        search_query = self.query_rewriter.invoke(query)
        print(f"Original query: {query}")
        print(f"Rewritten query: {search_query}")

        # 2. RETRIEVE + RERANK
        docs = self.retriever.invoke(search_query)

        # 3. UNPACK CONTEXT
        context = [
            doc.page_content
            for doc in docs
        ]

        # 4. GENERATE ANSWER
        answer = generate(query, context)

        # 5. RETURN EVALUATION DATA
        return {
            "query": query,
            "rewritten_query": search_query,
            "context": context,
            "answer": answer,
        }



# quick manual smoke test: python -m src.rag_pipeline
# run with: python -m src.rag_pipeline
if __name__ == "__main__":
    rag = RagPipeline()          # about 14 s, paid once
    rag.invoke("warm up")        # first call is slower, so do it now

    while True:
        q = input("\nQuestion (or 'exit'): ").strip()
        if q.lower() == "exit":
            break
        if not q:
            continue

        start = time.perf_counter()
        result = rag.invoke(q)
        print("QUERY:  ", result["query"])
        print("ANSWER: ", result["answer"])
        print("\nCONTEXT CHUNKS:")
        for i, chunk in enumerate(result["context"]):
            print(f"  [{i}] {chunk[:120]}...")