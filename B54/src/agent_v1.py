
import os
from uuid import uuid4

from datetime import datetime
from config import *
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import AIMessage, ToolMessage



LOCAL_MCP_URL = os.getenv(
    "LOCAL_MCP_URL",
    "http://127.0.0.1:8000/mcp"
)

mcp_client = MultiServerMCPClient({
    "documents": {
        "transport": "http",
        "url": LOCAL_MCP_URL
    },
    "tavily": {
        "transport": "http",
        "url": TAVILY_MCP_REMOTE_URL
    }
})

# Dùng chung một checkpointer cho toàn bộ Agent
# Mỗi thread_id có lịch sử riêng
# Phần này mọi người có thể dùng để đảm bảo mỗi người dùng sẽ có lịch sử chat riêng của họ
checkpointer = InMemorySaver()


async def build_agent():

    tools = await mcp_client.get_tools()

    print("Các MCP tools:")
    for t in tools:
        print("-", t.name)

    llm = init_chat_model(
        model="google_genai:gemini-3.5-flash-lite",
        temperature=0.0
    )

    agent = create_agent(
        model=llm,
        tools=tools,
        checkpointer=checkpointer,
        system_prompt=f"""
Hôm nay là {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}.

Bạn là trợ lý AI chuyên về an toàn thông tin
và phòng chống lừa đảo trực tuyến tại Việt Nam.

Nhiệm vụ của bạn là trả lời câu hỏi của người dùng sử dụng các công cụ cần thiết.

Bạn có hai nhóm công cụ:

1. search_document:
   - Tìm kiếm nội dung trong hai cẩm nang
     an toàn trực tuyến và phòng chống lừa đảo.
   - Sử dụng khi cần kiến thức, hướng dẫn,
     phương pháp phòng tránh và xử lý.

2. Tavily Search:
   - Tìm thông tin mới trên Internet.
   - Sử dụng khi người dùng hỏi về tin tức,
     cảnh báo mới hoặc thông tin chưa có
     trong tài liệu nội bộ.

Nguyên tắc:
- Ưu tiên tài liệu nội bộ cho câu hỏi về cẩm nang.
- Sử dụng Tavily cho thông tin cần cập nhật.
- Có thể kết hợp cả hai nguồn khi cần.
- Không tự bịa nội dung hay nguồn tham khảo.
- Trích dẫn tên tài liệu, trang hoặc URL nếu có.
- Nếu không tìm thấy bằng chứng, hãy nói rõ.
- Sử dụng lịch sử để hiểu câu hỏi tiếp nối.
- Trả lời bằng tiếng Việt.
"""
    )

    return agent

def extract_text(content):
    """Sử dụng để tách nội dung trong từng chunk stream về

    """
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
        )

    return ""

async def stream_chat(
    agent, question, user_id, conversation_id
):
    """
    Stream sự kiện Agent.

    Mỗi sự kiện trả về:
        {
            "type": "token" | "tool_call" |
                    "tool_result" | "done",
            "content": str
        }

    Lịch sử tách theo:
        user_id + conversation_id

    Args:
        agent: agent được tạo
        question: str: câu hỏi của người dùng
        user_id: str: id của người dùng
        conversation_id: str: id của cuộc hội thoại
    """
    # đoạn này giúp cả lớp định danh 1 đoạn chat qua user_id và conversation_id
    thread_id = f"{user_id}:{conversation_id}"

    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": 10,
        "run_name": "Advanced RAG Agent",
        "metadata": {
            "user_id": user_id,
            "session_id": thread_id,
            "conversation_id": conversation_id
        }
    }

    # Mọi người sẽ không phải gửi lại toàn bộ lịch sử 
    # Phần này checkpointer sẽ tự xử lý mọi người không phải lo lắng
    async for event in agent.astream(
        {
            "messages": [
                {"role": "user", "content": question}
            ]
        },
        config=config,
        stream_mode=["messages", "updates"],
        version="v2"
    ):

        mode = event["type"]
        data = event["data"]

        if mode == "messages":
            chunk, metadata = data
            # Ta chỉ stream những messages của LLM trong agent thôi còn lại bỏ qua
            if metadata.get("langgraph_node") != "model":
                continue
            if getattr(chunk, "tool_call_chunks", None):
                continue
            token = extract_text(chunk.content)

            if token:
                yield {
                    "type": "token",
                    "content": token
                }
        elif mode == "updates":
            for _, update in data.items():
                for msg in update.get("messages", []):
                    if isinstance(msg, AIMessage):
                        for call in msg.tool_calls:
                            yield {
                                "type": "tool_call",
                                # bản chất của cách viết này là nó hiểu thành 2 dòng thôi nha mọi người
                                # tránh mọi người đọc lại khó hiểu
                                "content": (
                                    f"{call['name']}: "
                                    f"{call['args']}"
                                )
                            }
                    elif isinstance(msg, ToolMessage):
                        yield {
                            "type": "tool_result",
                            "content": (
                                f"{msg.name}: "
                                f"{extract_text(msg.content)[:300]}"
                            )
                        }

    yield {
        "type": "done",
        "content": thread_id
    }

if __name__ == "__main__":
    # đoạn code dưới đây cho mọi người test trước stream ra ta có gì trông như nào
    # khi triển khai agent nhất luồng stream phải đọc các kiến thức liên quan đến 
    # bất đồng bộ trong python. Thư viện phổ biến được dùng nhất là asyncio ai hứng thú mọi người
    # có thể đọc thêm
    import asyncio

    async def test_stream(agent):
        config = {
            "configurable": {
                "thread_id": "demo_user:chat_01"
            },
            "recursion_limit": 20
        }

        async for event in agent.astream(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Phishing là gì?"
                    }
                ]
            },
            config=config,
            stream_mode=["messages", "updates"],
            version="v2"
        ):
            mode = event["type"]
            data = event["data"]

            if mode == "messages":
                chunk, __ = data
                # in ra các token được stream
                print("[TOKEN]", chunk.content)

            elif mode == "updates":
                # in ra các bước hiện tại
                print("[STEP]", data)

    async def main():
        agent = await build_agent()
        await test_stream(agent)

    asyncio.run(main())


