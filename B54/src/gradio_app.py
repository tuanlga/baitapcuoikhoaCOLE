import asyncio
import uuid
import gradio as gr

from agent_v1 import build_agent, stream_chat

# 1 agent cho mọi người dùng những khác nhau user_id và conversation_id
agent = asyncio.run(build_agent())


def new_user_id():
    return uuid.uuid4().hex

def new_conversation_id():
    return uuid.uuid4().hex

async def respond(message, history, user_id, conversation_id):
    history = list(history or [])
    question = (message or "").strip()
    if not question:
        yield history, "", "", "Bạn chưa nhập câu hỏi."
        return

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": "⏳ Đang xử lý..."})

    text = ""
    tool_logs = []
    status = "Đang chạy Agent..."
    yield history, "", "", status

    try:
        async for event in stream_chat(
            agent=agent,
            question=question,
            user_id=user_id,
            conversation_id=conversation_id,
        ):
            kind = event.get("type")
            content = str(event.get("content", ""))

            if kind == "token":
                if content:
                    text += content
                    history[-1]["content"] = text
                    status = "Gemini đang sinh câu trả lời..."

            elif kind == "tool_call":
                tool_logs.append(f"🔧 CALL  {content}")
                status = "Agent đang gọi MCP tool..."

            elif kind in ("tool_result", "tool_error"):
                # Hiển thị tool lỗi hoặc có kết quả
                is_error = kind == "tool_error" or (
                    "error executing tool" in content.lower()
                    or "status='error'" in content.lower()
                    or '"status": "error"' in content.lower()
                )
                tool_logs.append(("❌ ERROR " if is_error else "✅ RESULT ") + content[:600])
                status = "MCP tool báo lỗi" if is_error else "Đã nhận kết quả MCP tool"

            elif kind == "done":
                status = "Hoàn thành"

            # Both chatbot and trace update after every event.
            yield history, "\n\n".join(tool_logs), "", status

        if not text:
            history[-1]["content"] = "Agent đã kết thúc nhưng không trả về văn bản. Xem Agent Trace để kiểm tra."

    except Exception as exc:
        status = "Lỗi khi chạy Agent"
        history[-1]["content"] = f"❌ {type(exc).__name__}: {exc}"
        tool_logs.append(f"❌ {type(exc).__name__}: {exc}")

    yield history, "\n\n".join(tool_logs), "", status


def reset_chat():
    # New thread: the old checkpoint remains, but this chat starts empty.
    return [], "", "", "Cuộc hội thoại mới", new_conversation_id()


with gr.Blocks(title="Advanced RAG — MCP Streaming") as demo:
    gr.Markdown("# Advanced RAG — MCP Streaming\nGemini · Qdrant MCP · Tavily MCP · LangChain")
    # Biến này sẽ không bị chia sẻ giữa tất cả người dùng 
    user_state = gr.State(value=new_user_id)
    chat_state = gr.State(value=new_conversation_id)

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(label="Chatbot", height=520)
            question = gr.Textbox(label="Câu hỏi", placeholder="Phishing là gì?", lines=2)
            with gr.Row():
                send = gr.Button("Gửi", variant="primary")
                new = gr.Button("New Chat")
        with gr.Column(scale=2):
            status = gr.Textbox(label="Trạng thái", value="Sẵn sàng", interactive=False)
            trace = gr.Textbox(label="Agent Trace (MCP Tools)", lines=22, interactive=False)

    inputs = [question, chatbot, user_state, chat_state]
    outputs = [chatbot, trace, question, status]

    send_event = send.click(respond, inputs=inputs, outputs=outputs,
                            concurrency_limit=1, concurrency_id="agent_chat")
    submit_event = question.submit(respond, inputs=inputs, outputs=outputs,
                                   concurrency_limit=1, concurrency_id="agent_chat")

    new.click(
        reset_chat,
        inputs=[],
        outputs=[chatbot, trace, question, status, chat_state],
        cancels=[send_event, submit_event],
    )


demo.queue(default_concurrency_limit=1)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)