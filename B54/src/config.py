import os
from dotenv import load_dotenv
from pathlib import Path

# Đây là lệnh mọi người lấy đường dẫn của folder B54 nha
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
TAVILY_MCP_REMOTE_URL = os.getenv("TAVILY_MCP_REMOTE_URL")
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT")
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME")
TOPK_SEARCH = os.getenv("TOPK_SEARCH")
