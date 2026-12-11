from sentence_transformers import CrossEncoder
from src.retriever import load_store
from langsmith import traceable

# small, fast, CPU-friendly reranker. Downloads once (~80MB) on first run.
CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankingRetriever:
    def __init__(self, fetch_k=10, top_k=5):
        self.store = load_store()
        self.reranker = CrossEncoder(CROSS_ENCODER)
        self.fetch_k = fetch_k   # how many the bi-encoder brings back (over-retrieve)
        self.top_k = top_k       # how many survive after reranking

    @traceable(run_type="retriever", name="RerankingRetriever")
    def invoke(self, query):
        # 1. OVER-RETRIEVE: fast bi-encoder, deliberately more than we need
        candidates = self.store.similarity_search(query, k=self.fetch_k)

        # 2. RERANK: score each (query, chunk) pair TOGETHER with the cross-encoder
        pairs = [(query, doc.page_content) for doc in candidates]
        scores = self.reranker.predict(pairs)

        # 3. SORT by score, keep the best top_k
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[: self.top_k]]
    
    


# import torch
# from sentence_transformers import CrossEncoder
# from src.retriever import load_store
# from langsmith import traceable

# # Multilingual reranker. Downloads once (a bit over 2 GB) on first run.
# CROSS_ENCODER = "BAAI/bge-reranker-v2-m3"


# class RerankingRetriever:
#     def __init__(self, fetch_k=20, top_k=5):
#         self.store = load_store()
#         device = "cuda" if torch.cuda.is_available() else "cpu"
#         self.reranker = CrossEncoder(CROSS_ENCODER, device=device, max_length=512)
#         if device == "cuda":
#             self.reranker.model.half()  # FP16 to save VRAM
#         self.fetch_k = fetch_k   # how many the bi-encoder brings back (over-retrieve)
#         self.top_k = top_k       # how many survive after reranking

#     @traceable(run_type="retriever", name="RerankingRetriever")
#     def invoke(self, query):
#         # 1. OVER-RETRIEVE: fast bi-encoder, deliberately more than we need
#         candidates = self.store.similarity_search(query, k=self.fetch_k)
#         if not candidates:
#             return []

#         # 2. RERANK: score each (query, chunk) pair TOGETHER with the cross-encoder
#         pairs = [(query, doc.page_content) for doc in candidates]
#         scores = self.reranker.predict(pairs, batch_size=8)

#         # 3. SORT by score, keep the best top_k
#         ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
#         return [doc for doc, _ in ranked[: self.top_k]]    



# import voyageai
# from src.retriever import load_store
# from langsmith import traceable

# # Cloud-based reranker
# RERANK_MODEL = "rerank-3"

# import time
# import voyageai

# from src.retriever import load_store
# from langsmith import traceable

# RERANK_MODEL = "rerank-3"


# class RerankingRetriever:
#     def __init__(self, fetch_k=10, top_k=5):
#         self.store = load_store()
#         self.reranker = voyageai.Client(max_retries=3)

#         self.fetch_k = fetch_k
#         self.top_k = top_k

#         # Free tier: 3 requests per minute.
#         # Wait 21 seconds between API requests.
#         self.min_request_interval = 21
#         self.last_request_time = 0

#     @traceable(run_type="retriever", name="RerankingRetriever")
#     def invoke(self, query):
#         # 1. OVER-RETRIEVE
#         candidates = self.store.similarity_search(
#             query,
#             k=self.fetch_k
#         )

#         if not candidates:
#             return []

#         # 2. RATE LIMIT: ensure 21 seconds between API requests
#         elapsed = time.monotonic() - self.last_request_time
#         wait_time = self.min_request_interval - elapsed

#         if wait_time > 0:
#             time.sleep(wait_time)

#         # 3. RERANK
#         result = self.reranker.rerank(
#             query=query,
#             documents=[doc.page_content for doc in candidates],
#             model=RERANK_MODEL,
#             top_k=min(self.top_k, len(candidates))
#         )

#         self.last_request_time = time.monotonic()

#         # 4. RETURN RERANKED DOCUMENTS
#         return [
#             candidates[item.index]
#             for item in result.results
#         ]

