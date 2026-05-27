# OllaChat — Local LLM Chat System

**Gradio + Ollama + Gemma3 4b** 기반의 로컬 LLM 채팅 시스템. Open WebUI 없이 단일 Python 파일로 구축한다.

---

## 전체 구조

```
사용자 → Gradio (Frontend + Backend) → Ollama (Interface/Engine) → Gemma3 4b (Model)
```

---

## 레이어 정의 및 오픈소스 매핑

| 레이어 | 역할 | 오픈소스 후보 | 본 프로젝트 선택 |
|-------|------|-------------|----------------|
| **Frontend + Backend** | 웹 UI + API 서버 | Open WebUI, **Gradio**, Streamlit, LibreChat | **Gradio** |
| **Engine** | 모델 로드 및 추론 실행 | **Ollama**, llama.cpp, vLLM, MLX-LM | **Ollama** |
| **Model** | 언어 이해/생성 | **Gemma3**, Llama 3, Mistral, Qwen2 | **Gemma3 4b** |

---

## 레이어별 상세

### Frontend + Backend: Gradio

브라우저에서 `localhost:8000`으로 접속하는 웹 인터페이스이자 동시에 FastAPI 백엔드 서버이다. 채팅 UI, 메시지 스트리밍, 대화 상태 관리 등 Frontend와 Backend를 동시에 담당한다.

`pip install gradio` 한 번으로 **Svelte로 빌드된 웹 UI(Frontend)** 와 **FastAPI 기반 서버(Backend)** 가 함께 설치된다. 별도의 프레임워크 조합 없이 단일 Python 파일로 전체 스택을 구성할 수 있다.

사용자의 입력을 받아 Ollama API로 라우팅하고, Streaming Response를 실시간으로 UI에 반영한다. 모든 대화 상태는 Gradio의 `Chatbot` 컴포넌트가 관리하며, 사용자가 메시지를 보낼 때마다 이전 대화 내역을 함께 Ollama에 전달하여 맥락을 유지한다.

### API 레이어

Frontend/Backend와 엔진 사이의 통신 규격이다. OpenAI가 정의한 REST API 형식이 업계 표준이다.

```json
{
  "model": "gemma3:4b",
  "messages": [
    { "role": "user", "content": "안녕?" }
  ]
}
```

Ollama는 OpenAI 호환 API를 내장하고 있어 `localhost:11434`에서 자동으로 API 서버가 실행된다. Claude, Gemini 등도 동일한 형식을 지원하므로, Gradio 코드 변경 없이 엔진만 교체하거나 모델만 교체하는 것이 가능하다.

단, Tool Calling(AI가 외부 도구를 호출하는 기능)은 아직 표준이 없어 모델마다 형식이 다르다.

### Engine: Ollama

`localhost:11434`에서 REST API 서버로 동작하는 추론 엔진이다. 모델 로드 및 관리, 실제 추론 실행, 응답 반환을 처리한다.

GGUF 형식으로 양자화된 모델을 CPU/GPU에 로드하여 실행하며, Apple Silicon에서는 Metal 가속을 지원한다. 엔진의 역할은 모델(AI의 두뇌)과 사용자 사이를 물리적으로 연결하는 것이다.

비교 대안:
- **MLX-LM**: Apple Silicon 전용, Ollama 대비 약 10~30% 빠름
- **vLLM**: 서버용 고성능 엔진, PagedAttention으로 메모리 효율 우수
- **llama.cpp**: 경량 엔진, CPU 추론에 강함
- **TensorRT-LLM**: NVIDIA GPU 특화, 최고 성능

### Model: Gemma3 4b

실제 언어 추론을 수행하는 모델이다. 방대한 텍스트 데이터를 학습한 결과가 압축된 GGUF 파일로 존재하며, Ollama가 이를 로컬 머신의 메모리에 로드하여 실행한다.

- Google의 오픈소스 모델
- 한국어를 포함한 다국어 지원 우수
- 3.3GB 크기로 로컬 실행에 적합
- `ollama pull gemma3:4b` 한 줄로 설치
- 완전히 로컬에서 실행되어 인터넷 연결 없이도 사용 가능

---

## 설치 및 실행

### 사전 요구사항

- Ollama 설치 및 실행
- Python 3.10+

### 1. 모델 다운로드

```bash
ollama pull gemma3:4b
ollama list
```

### 2. Python 패키지 설치

```bash
pip install gradio httpx
```

### 3. 실행

```bash
python3 main.py
```

브라우저에서 `http://localhost:8000` 접속.

---

## 데이터 흐름

```
사용자 입력 "안녕?"
    ↓
Gradio Textbox → respond() 호출
    ↓
history (대화 내역) + 새 메시지를 OpenAI 포맷으로 변환
    ↓ extract_text() ← Gradio 복합 포맷을 문자열로 변환
httpx.stream(POST http://localhost:11434/api/chat)
    ↓
Ollama → Gemma3 4b 추론 (Streaming)
    ↓
청크 단위 응답 수신
    ↓
Gradio Chatbot UI 실시간 업데이트 (yield)
    ↓
응답 완료 → Textbox 초기화
```

### 핵심 코드 (`main.py`)

```python
import json, httpx, gradio as gr

MODEL = "gemma3:4b"
OLLAMA_CHAT = "http://localhost:11434/api/chat"

def extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content if isinstance(c, dict))
    return str(content) if content else ""

with gr.Blocks(fill_height=True) as demo:
    gr.Markdown("# ◈ OllaChat\nEngine: **Ollama** · Model: **" + MODEL + "**")
    chatbot = gr.Chatbot(label="", show_label=False)
    msg = gr.Textbox(placeholder="메시지를 입력하세요...", show_label=False, container=False)

    def respond(message, history):
        ollama_messages = []
        for r in history:
            ollama_messages.append({
                "role": r["role"],
                "content": extract_text(r.get("content", ""))
            })
        ollama_messages.append({"role": "user", "content": message})
        yield history + [{"role": "user", "content": message},
                         {"role": "assistant", "content": ""}]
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
                        yield history + [{"role": "user", "content": message},
                                         {"role": "assistant", "content": full}]

    msg.submit(respond, [msg, chatbot], chatbot).then(lambda: "", None, msg)

demo.launch(server_name="0.0.0.0", server_port=8000)
```

---

## 실행 결과

| 항목 | 측정값 |
|------|-------|
| 최초 응답 시간 | 약 5~7초 (모델 로딩 포함) |
| 이후 응답 시간 | 약 0.3~1초 |
| 추론 속도 | 약 25~35 tok/s (Apple Silicon Metal) |
| 메모리 사용량 | 약 4GB |

<img width="1495" height="636" alt="Screenshot 2026-05-27 at 11 23 28 AM" src="https://github.com/user-attachments/assets/06647085-7af9-4500-bc3f-36afb89c8000" />

---

## 트러블슈팅

| 문제 | 원인 | 해결 |
|-----|------|------|
| 첫 응답만 오고 두 번째 응답이 공백 | Gradio 6.x Chatbot이 content를 `[{"text":"...","type":"text"}]` 형식으로 저장 | `extract_text()`로 문자열 변환 |
| Port 8000 충돌 | 이전 프로세스가 포트 점유 | `kill $(lsof -ti:8000)` |
| ModuleNotFoundError | 잘못된 Python 인터프리터 사용 | `/Library/Frameworks/Python.framework/Versions/3.13/bin/python3` 사용 |
| Gradio 6.x API 오류 | `css`, `theme` 파라미터가 `Blocks()` → `launch()`로 이동 | Gradio 6.0 변경사항 반영 |

---

## 핵심 요약

전체 스택이 로컬에서 완전히 동작하기 때문에 개인정보 유출 우려가 없고 인터넷 없이도 사용 가능하다. OpenAI 호환 API 표준 덕분에 각 레이어를 독립적으로 교체할 수 있어 확장성이 높다.

Gradio를 통해 Frontend와 Backend를 통합함으로써 **최소한의 코드로 로컬 LLM 채팅 시스템**을 구축할 수 있으며, Ollama + Gemma3 4b 조합은 **Apple Silicon에서 무료로 동작하는 실용적인 로컬 AI 환경**을 제공한다.
