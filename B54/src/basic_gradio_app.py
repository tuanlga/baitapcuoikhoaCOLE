# Đây là đoạn code gradio mình viết cho mọi người mới bắt đầu

import gradio as gr

def event_click(text):
    return "Click: " + text

with gr.Blocks("Test gradio") as demo:
    text_box = gr.Textbox(label="Test")
    output_text_box = gr.Textbox(label="Output test")
    button = gr.Button("Tên button")

    # sự kiện click
    button.click(
        event_click,
        inputs=[text_box],
        outputs=[output_text_box]
    )

demo.launch(server_name="127.0.0.1", server_port=7860)