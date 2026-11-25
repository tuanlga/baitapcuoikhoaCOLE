# Mục tiêu: xây dựng mcp server cung cấp các công cụ về tư vấn sản phẩm
# Cách thức cài đặt: pip install -r requirements.txt 

# Thư viện cho việc tạo MCP 
# Để cho dễ nhớ, mọi người cứ nhớ API ta có FastAPI còn MCP ta có FastMCP
from mcp.server.fastmcp import FastMCP
from models.rerank_model import bgem3_reranker
from models.embedding_model import bgem3_model
from databases.vector_database import QdrantSearch
from config import TOPK_SEARCH, QDRANT_COLLECTION_NAME

# Khởi tạo MCP Server
mcp = FastMCP("Tài liệu An toàn thông tin")
searcher = QdrantSearch()
TOPK_SEARCH = int(TOPK_SEARCH)

# Bản chất nó khá giống mọi người định nghĩa công cụ 
# ta thay tool -> mcp.tool()
# Cách viết tên công cụ và mô tả công cụ giống những gì ta học
# về tool calling hay function calling

# MCP tool 1
@mcp.tool()
def search_document(query: str) -> dict:
    """
    Tìm kiếm kiến thức và hướng dẫn về an toàn thông tin,
    bảo mật tài khoản và phòng chống lừa đảo trực tuyến
    từ các cẩm nang tiếng Việt của Cục An toàn thông tin.

    SỬ DỤNG CÔNG CỤ NÀY KHI NGƯỜI DÙNG HỎI VỀ:

    1. Bảo mật tài khoản trực tuyến:
       - Cách tạo và quản lý mật khẩu an toàn.
       - Xác thực hai bước (2FA).
       - Bảo vệ thông tin cá nhân và tài khoản ngân hàng.
       - Chia sẻ thông tin an toàn trên Internet.

    2. Nhận diện các hình thức lừa đảo trực tuyến:
       - Giả danh công an, ngân hàng, cơ quan nhà nước.
       - Lừa đảo qua điện thoại, SMS, email và mạng xã hội.
       - Website giả mạo, đường link độc hại, mã QR lừa đảo.
       - Ứng dụng giả mạo và phần mềm chứa mã độc.
       - Lừa đảo tài chính, chiếm đoạt tài khoản và tài sản.
       - Lợi dụng deepfake để giả mạo danh tính.

    3. Phát hiện dấu hiệu lừa đảo:
       - Nhận biết cuộc gọi hoặc tin nhắn đáng ngờ.
       - Kiểm tra email, đường link và website giả mạo.
       - Nhận biết hành vi thao túng tâm lý.
       - Phát hiện yêu cầu chuyển tiền hoặc cung cấp OTP.

    4. Phòng tránh và xử lý lừa đảo:
       - Các nguyên tắc phòng chống lừa đảo trực tuyến.
       - Cách xử lý khi nghi ngờ hoặc đã bị lừa đảo.
       - Các bước bảo vệ tài khoản và thông tin cá nhân.
       - Cách lưu bằng chứng và báo cáo hành vi lừa đảo.
       - Quy tắc "6 KHÔNG" khi sử dụng Internet.

    Công cụ thực hiện tìm kiếm ngữ nghĩa trên Qdrant,
    sau đó sử dụng BGE Reranker để xếp hạng lại kết quả.

    CHỈ SỬ DỤNG để truy xuất thông tin từ các tài liệu
    đã được lưu trong cơ sở dữ liệu.
    Công cụ không tìm kiếm thông tin thời gian thực,
    không kiểm tra trực tiếp URL và không xác minh
    số điện thoại hay tài khoản có lừa đảo hay không.

    Args:
        query: Câu hỏi hoặc nội dung cần tìm kiếm
            bằng tiếng Việt. Nên mô tả rõ chủ đề cần tra cứu.

    Returns:
        dict: Kết quả gồm trạng thái tìm kiếm,
        câu hỏi, số tài liệu và danh sách các đoạn
        văn bản liên quan, kèm điểm similarity
    """
    query_vector = bgem3_model.encode(
        query,
        normalize_embeddings=True
    )
    results = searcher.search(
        collection_name=QDRANT_COLLECTION_NAME,
        vector_query=query_vector,
        top_k=20
    )
    documents = []

    for point in results:
        payload = point.payload or {}

        documents.append({
            "id": str(point.id),
            "content": payload.get("content", ""),
            "source": payload.get("source", ""),
            "page": payload.get("page"),
            "chunk_id": payload.get("chunk_id"),
            "vector_score": float(point.score)
        })

    documents = [
        doc for doc in documents
        if doc["content"].strip()
    ]

    if not documents:
        return {
            "status": "success",
            "query": query,
            "total": 0,
            "documents": []
        }

    pairs = [
        (query, doc["content"])
        for doc in documents
    ]

    scores = bgem3_reranker.predict(pairs)

    for doc, score in zip(documents, scores):
        doc["rerank_score"] = float(score)

    documents.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return {
        "status": "success",
        "query": query,
        "total": min(TOPK_SEARCH, len(documents)),
        "documents": documents[:TOPK_SEARCH]
    }


if __name__ == "__main__":
    mcp.run(transport="streamable-http") # có thể đổi sang stdio




