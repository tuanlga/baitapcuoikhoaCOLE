import os
import json
import re
import fitz  # Đây là thư viện pymupdf

DATA_DIR = "data"
OUTPUT_FILE = "chunks.json"

def clean_text(text: str) -> str:
    # Gộp nhiều khoảng trắng / xuống dòng thừa thành 1 khoảng trắng hoặc xuống dòng gọn gàng
    text = re.sub(r'\n{2,}', '\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()

def read_pdf_with_pymupdf(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    full_text = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")
        if text:
            full_text.append(text)
    doc.close()
    return clean_text("\n".join(full_text))

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        # Nếu chưa hết văn bản, cố gắng cắt ở dấu xuống dòng hoặc dấu chấm gần nhất để không đứt giữa chừng chữ
        if end < text_length:
            split_pos = text.rfind('\n', start, end)
            if split_pos == -1:
                split_pos = text.rfind('. ', start, end)
            if split_pos != -1 and split_pos > start + chunk_size // 2:
                end = split_pos + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start = end - overlap
        if start <= 0:
            break
    return chunks

def main():
    if not os.path.exists(DATA_DIR):
        print(f"Không tìm thấy thư mục '{DATA_DIR}'. Hãy tạo thư mục và bỏ file PDF vào!")
        return

    all_chunks = []
    pdf_files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")]

    if not pdf_files:
        print(f"Chưa có file .pdf nào trong thư mục '{DATA_DIR}'.")
        return

    for filename in pdf_files:
        pdf_path = os.path.join(DATA_DIR, filename)
        print(f"Đang đọc: {filename}...")
        text = read_pdf_with_pymupdf(pdf_path)
        
        if len(text) < 100:
            print(f"  [Cảnh báo] File {filename} đọc được rất ít chữ (có thể là PDF dạng ảnh scan).")
            continue

        chunks = chunk_text(text, chunk_size=800, overlap=150)
        for i, content in enumerate(chunks):
            all_chunks.append({
                "id": f"{filename}_chunk_{i}",
                "source": filename,
                "content": content
            })
        print(f"  -> Đã tạo {len(chunks)} chunks từ {filename}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"\nHoàn tất! Tổng cộng {len(all_chunks)} chunks đã được lưu vào '{OUTPUT_FILE}'.")

if __name__ == "__main__":
    main()