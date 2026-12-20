# cole_k9_llm_rag

## Cài đặt
Sử dụng Python >= 3.12

# Hệ thống Hỏi đáp Luật Giao thông Đường bộ (RAG)

Ứng dụng hỏi đáp về Luật Giao thông đường bộ Việt Nam sử dụng **PyMuPDF**, **BGE-M3 Embedding**, **FAISS Vector DB**, **Gemini LLM** và giao diện **Gradio**.

## Cấu trúc thư mục
- `data/`: Chứa các văn bản PDF luật giao thông đường bộ.
- `process_data.py`: Đọc PDF bằng PyMuPDF (`fitz`) và chia nhỏ văn bản (chunking) → xuất `chunks.json`.
- `build_vector_db.py`: Tạo embedding bằng `BAAI/bge-m3` và lưu chỉ mục FAISS (`traffic_law.index`, `chunks_metadata.json`).
- `app.py`: Luồng RAG và giao diện hỏi đáp web bằng Gradio.

## Cách cài đặt và chạy
1. Tạo và kích hoạt môi trường ảo:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows