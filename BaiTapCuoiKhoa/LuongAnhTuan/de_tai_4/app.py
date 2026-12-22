import json
import os
import faiss
import numpy as np
import gradio as gr
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai

# 1. Đọc API Key từ file .env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("Chưa tìm thấy GEMINI_API_KEY trong file .env!")

client = genai.Client(api_key=api_key)

# 2. Cấu hình đường dẫn & model (phải trùng với Bước 3)
INDEX_FILE = "traffic_law.index"
METADATA_FILE = "chunks_metadata.json"
EMBED_MODEL_NAME = "BAAI/bge-m3"
LLM_MODEL_NAME = "gemini-3.5-flash-lite"

print("Đang tải FAISS index và metadata...")
index = faiss.read_index(INDEX_FILE)
with open(METADATA_FILE, "r", encoding="utf-8") as f:
    chunks_metadata = json.load(f)

print(f"Đang tải mô hình Embedding '{EMBED_MODEL_NAME}'...")
embed_model = SentenceTransformer(EMBED_MODEL_NAME)
print("Đã sẵn sàng!")

# 3. Hàm Retrieval: Tìm kiếm top_k đoạn luật liên quan nhất từ FAISS
def retrieve_relevant_chunks(question: str, top_k: int = 5):
    q_vector = embed_model.encode([question], normalize_embeddings=True)
    q_vector = np.array(q_vector, dtype="float32")
    
    scores, indices = index.search(q_vector, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            item = chunks_metadata[idx]
            results.append({
                "source": item["source"],
                "content": item["content"],
                "score": float(score)
            })
    return results

# 4. Hàm RAG Pipeline: Kết hợp ngữ cảnh luật + câu hỏi gửi cho LLM
def answer_question(message: str, history: list):
    if not message.strip():
        return "Vui lòng nhập câu hỏi về luật giao thông đường bộ."

    # Bước Retrieval
    retrieved = retrieve_relevant_chunks(message, top_k=5)
    
    context_parts = []
    for i, item in enumerate(retrieved, start=1):
        context_parts.append(
            f"[Đoạn {i} - Nguồn: {item['source']}]\n{item['content']}"
        )
    context_text = "\n\n---\n\n".join(context_parts)

    # Bước Augmentation (Tạo Prompt)
    prompt = f"""Bạn là trợ lý pháp luật chuyên tư vấn về Luật Giao thông đường bộ Việt Nam.
Hãy trả lời câu hỏi của người dùng dựa trên các đoạn văn bản pháp luật được cung cấp dưới đây.
Yêu cầu:
- CHỈ trả lời các câu hỏi liên quan đến pháp luật và Luật Giao thông đường bộ Việt Nam dựa trên ngữ cảnh được cung cấp.
- Nếu câu hỏi KHÔNG liên quan đến pháp luật / giao thông đường bộ, hãy từ chối lịch sự: "Xin lỗi, tôi là trợ lý chuyên tư vấn về Luật Giao thông đường bộ Việt Nam nên không thể trả lời câu hỏi không liên quan đến pháp luật." (và không liệt kê nguồn tài liệu).
- Trả lời chính xác, rõ ràng, trích dẫn cụ thể tên văn bản (file nguồn), Điều/Khoản nếu có.

=== NGỮ CẢNH PHÁP LUẬT ===
{context_text}

=== CÂU HỎI ===
{message}

=== CÂU TRẢ LỜI ==="""

    # Bước Generation (Gọi Gemini LLM)
    try:
        response = client.models.generate_content(
            model=LLM_MODEL_NAME,
            contents=prompt
        )
        answer = response.text
    except Exception as e:
        return f"Đã xảy ra lỗi khi gọi Gemini API: {e}"

    # Hiển thị thêm danh sách file nguồn đã tham khảo ở cuối câu trả lời
    sources_used = sorted(set(item["source"] for item in retrieved))
    source_note = "\n\n---\n**Nguồn tài liệu đã tra cứu:**\n" + "\n".join(f"- `{s}`" for s in sources_used)
    return answer + source_note

# 5. Khởi tạo giao diện hỏi đáp với Gradio
demo = gr.ChatInterface(
    fn=answer_question,
    title="Hệ thống Hỏi đáp Luật Giao thông Đường bộ (RAG)",
    description="Đặt câu hỏi về quy định, mức phạt hoặc biển báo giao thông đường bộ. Hệ thống sử dụng PyMuPDF + BGE-M3 + FAISS + Gemini.",
    examples=[
        "Vượt đèn đỏ đối với xe máy bị phạt bao nhiêu tiền?",
        "Nồng độ cồn cho phép khi lái xe ô tô là bao nhiêu?",
        "Không đội mũ bảo hiểm khi đi xe máy bị xử phạt thế nào?"
    ]
)

if __name__ == "__main__":
    demo.launch(inbrowser=True)