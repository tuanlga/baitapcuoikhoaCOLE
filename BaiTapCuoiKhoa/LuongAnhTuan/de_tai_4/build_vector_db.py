import json
import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_FILE = "chunks.json"
INDEX_FILE = "traffic_law.index"
METADATA_FILE = "chunks_metadata.json"

# Mô hình Embedding hỗ trợ tiếng Việt rất tốt (theo bài học COLE.VN)
MODEL_NAME = "BAAI/bge-m3"
# Mẹo: Nếu máy RAM < 8GB hoặc tải quá lâu, bạn có thể đổi sang bản nhẹ hơn:
# MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def main():
    if not os.path.exists(CHUNKS_FILE):
        print(f"Không tìm thấy '{CHUNKS_FILE}'. Hãy chạy process_data.py trước!")
        return

    print("1. Đang đọc file chunks.json...")
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    texts = [item["content"] for item in chunks]
    print(f"   -> Tổng cộng {len(texts)} đoạn văn bản (chunks).")

    print(f"2. Đang tải mô hình Embedding '{MODEL_NAME}'...")
    print("   (Lần đầu chạy sẽ mất vài phút để tải mô hình về máy)")
    model = SentenceTransformer(MODEL_NAME)

    print("3. Đang chuyển đổi văn bản sang vector (Embedding)...")
    # normalize_embeddings=True giúp tính độ tương đồng Cosine bằng tích vô hướng (Inner Product)
    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        normalize_embeddings=True
    )
    embeddings = np.array(embeddings, dtype="float32")

    dimension = embeddings.shape[1]
    print(f"   -> Đã tạo ma trận vector kích thước: {embeddings.shape} (số chiều: {dimension})")

    print("4. Đang xây dựng và lưu FAISS Vector Database...")
    # Dùng IndexFlatIP (Inner Product) kết hợp với vector đã chuẩn hóa = Cosine Similarity
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    faiss.write_index(index, INDEX_FILE)

    # Lưu lại metadata (nội dung gốc + tên file nguồn) để ánh xạ ngược khi tìm kiếm
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"\nHoàn tất!")
    print(f" - Đã lưu FAISS index tại: '{INDEX_FILE}'")
    print(f" - Đã lưu metadata tại:    '{METADATA_FILE}'")

if __name__ == "__main__":
    main()