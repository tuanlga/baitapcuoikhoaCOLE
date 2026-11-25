from sentence_transformers import CrossEncoder

bgem3_reranker = CrossEncoder(
    "BAAI/bge-reranker-v2-m3",
    device="cpu"
)