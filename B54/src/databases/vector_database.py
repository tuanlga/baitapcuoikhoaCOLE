from qdrant_client import QdrantClient, models

class QdrantSearch:
    def __init__(self):
        self.client = QdrantClient(
            "http://localhost:6333"
        )

    def create_collection(self, collection_name, vector_size):
        """Tạo collection
        Args:
            collection_name: str: tên collection muốn tạo
            vector_size: int: kích thước vector
        """
        if self.client.collection_exists(collection_name):
            print("Collection đã tồn tại không tạo mới")
            return True

        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE
            )
        )
        return True

    def upsert_chunks(self, collection_name, chunks):
        """Thêm data vào vector database
        Args:
            collection_name: str: tên collection
            chunks: List[dict]: list các chunk đã thực hiện embedding
        """
        if not self.client.collection_exists(collection_name):
            print("Collection name is not exists")
            return False 
        
        points = [
            models.PointStruct(
                id=i,
                vector=chunk["embedding"],
                payload={
                    "content": chunk["text"],
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "chunk_id": chunk["id"]
                }
            )
            for i, chunk in enumerate(chunks)
        ]
        self.client.upsert(
            collection_name=collection_name,
            points=points,
            wait=True
        )
        return True

    def search(self, collection_name, vector_query, top_k):
        """Tìm kiếm tài liệu
        Args:
            collection_name: str: tên collection
            vector_query: np.ndarray: vector biểu diễn của query
            top_k: int: top k tài liệu tìm thấy
        """
        results = self.client.query_points(
            collection_name=collection_name,
            query=vector_query,
            # Cấu hình HNSW Search
            search_params=models.SearchParams(
                hnsw_ef=128, # chính là ef_search nói trong slide 
                exact=False
            ),
            # TopK = 3
            limit=top_k,
            # Trả về với payload
            with_payload=True
        )
        return results.points
