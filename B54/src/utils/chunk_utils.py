from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import hashlib

def split_chunk(pages, chunk_size=900, chunk_overlap=150):
    """Tạo chunk từ tập hợp các trang
    Args:
        pages: List: chứa các trang của các tài liệu
        cần chunk
        chunk_size: int: số kí tự tối đa trong 1 chunk
        chunk_overlap: int: số kí tự trùng lặp giữa 2 chunk
    Returns:
        chunks: chứa các chunk gồm các thông tin sau:
            - id: id của chunk tạo bởi hashlib giữa source, page và page_content
            - text: nội dung chunk
            - page: trang nào
            - source: nội dung từ file nào
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n", "\n", ". ", " ", ""
        ]
    )
    
    documents = [
        Document(
            page_content=doc["text"],
            metadata={
                "source": doc["source"],
                "page": doc["page"]
            }
        )
        for doc in pages
    ]
    chunks = splitter.split_documents(documents)
    # Kết quả trả về của chunks là dạng documents 
    # nên đoạn này mình chỉnh lại đầu ra một tí 
    # về dạng list cho dễ nha mọi người
    chunks = [
        {
            "text": chunk.page_content,
            "source": chunk.metadata["source"],
            "page": chunk.metadata["page"],
            "id": hashlib.sha256(
                f"{chunk.metadata['source']}|{chunk.metadata['page']}|{chunk.page_content}".encode('utf-8')
            ).hexdigest()[:12]
        }
        for chunk in chunks
    ]
    return chunks

if __name__ == "__main__":
    from read_utils import extract_pdf
    pages = extract_pdf(
        path=r"C:\Users\Admin\Downloads\vietnamese_advanced_rag\vietnamese_advanced_rag\data\pdfs\Cam_nang_An_toan_truc_tuyen_94504.pdf"
    )
    chunks = split_chunk(pages, chunk_size=500, chunk_overlap=100)
    print(chunks)
    