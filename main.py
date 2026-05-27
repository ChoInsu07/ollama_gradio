import json, httpx, gradio as gr

MODEL = "gemma3:4b"
OLLAMA_CHAT = "http://localhost:11434/api/chat"

def extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content if isinstance(c, dict))
    return str(content) if content else ""

css = "footer {display: none !important}"

with gr.Blocks(fill_height=True) as demo:
    gr.Markdown("# ◈ OllaChat\nEngine: **Ollama** · Model: **" + MODEL + "**")
    chatbot = gr.Chatbot(label="", show_label=False)
    msg = gr.Textbox(placeholder="메시지를 입력하세요...", show_label=False, container=False)
    clear = gr.ClearButton([msg, chatbot], value="대화 초기화")

    def respond(message, history):
        ollama_messages = []
        for r in history:
            ollama_messages.append({"role": r["role"], "content": extract_text(r.get("content", ""))})
        ollama_messages.append({"role": "user", "content": message})

        yield history + [{"role": "user", "content": message}, {"role": "assistant", "content": ""}]

        full = ""
        with httpx.Client(timeout=120) as client:
            with client.stream(
                "POST", OLLAMA_CHAT,
                json={"model": MODEL, "messages": ollama_messages, "stream": True},
            ) as resp:
                for line in resp.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    c = chunk.get("message", {}).get("content", "")
                    if c:
                        full += c
                        yield history + [{"role": "user", "content": message}, {"role": "assistant", "content": full}]

    msg.submit(respond, [msg, chatbot], chatbot).then(lambda: "", None, msg)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=8000, css=css,
                theme=gr.themes.Soft(primary_hue="violet"))
