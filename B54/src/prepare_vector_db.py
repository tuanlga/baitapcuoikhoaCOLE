from models.embedding_model import bgem3_model
from utils.read_utils import extract_pdf
from utils.chunk_utils import split_chunk
from databases.vector_database import QdrantSearch
import argparse
import os
import numpy as np

parser = argparse.ArgumentParser()

parser.add_argument(
    "--pdf_dir",
    type=str,
    required=True,
    help="Đường dẫn thư mục chứa PDF"
)

parser.add_argument(
    "--output",
    type=str,
    default="data/document_embedding.npy",
    help="Đường dẫn đầu ra"
)

parser.add_argument(
    "--collection_name",
    type=str,
    default="b54_learning",
    help="Tên collection"
)

args = parser.parse_args()

pdf_dir = args.pdf_dir
output_path = args.output
collection_name = args.collection_name

all_pages = []

# đọc toàn bộ tài liệu
for pdf_name in os.listdir(pdf_dir):
    if ".pdf" not in pdf_name:
        continue 
    pdf_path = os.path.join(pdf_dir, pdf_name)
    pages = extract_pdf(pdf_path)
    all_pages += pages 

# tạo chunk
chunks = split_chunk(all_pages, 500, 200)

# Lấy nội dung phục vụ embedding
documents = [
    chunk["text"]
    for chunk in chunks
]

# tạo vector embedding
doc_embeddings = bgem3_model.encode(
    documents,
    batch_size=16,
    normalize_embeddings=True
)
vector_size = doc_embeddings.shape[-1]

for i, chunk in enumerate(chunks):
    chunk["embedding"] = doc_embeddings[i]



np.save(output_path, chunks, allow_pickle=True)

vector_db = QdrantSearch()
vector_db.create_collection(collection_name, vector_size=vector_size)
success = vector_db.upsert_chunks(collection_name, chunks)
print("Trạng thái thêm vector thành công: ", success)


