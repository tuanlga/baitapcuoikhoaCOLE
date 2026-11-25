from sentence_transformers import SentenceTransformer
import numpy as np

# Load mô hình BGE-M3
bgem3_model = SentenceTransformer(
    "BAAI/bge-m3",
    device="cpu"  # Đổi thành "cuda" nếu mọi người có NVIDIA GPU
)






