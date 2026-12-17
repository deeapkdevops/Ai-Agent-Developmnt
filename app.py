import os
from collections.abc import Iterator

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from openai.types.chat import ChatCompletionMessageParam

load_dotenv()

st.set_page_config(page_title="Local LLM chat", page_icon=":material/chat:")
st.title("Local LLM chat")
st.caption("Ask a question and get an answer from your local Ollama model.")

base_url = (os.getenv("BASE_URL") or "http://localhost:11434").rstrip("/")
if not base_url.endswith("/v1"):
    base_url += "/v1"

model = os.getenv("MODEL", "").strip()
if not model:
    st.error("MODEL is missing. Set it in your .env file.")
    st.stop()

api_key = os.getenv("API_KEY") or "ollama"


@st.cache_resource
def create_client(base_url: str, api_key: str) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key)


def stream_response(messages: list[ChatCompletionMessageParam]) -> Iterator[str]:
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        content = chunk.choices[0].delta.content
        if isinstance(content, str) and content:
            yield content


def clear_chat() -> None:
    st.session_state.messages = []


if "messages" not in st.session_state:
    st.session_state.messages = []

client = create_client(base_url, api_key)

with st.sidebar:
    st.subheader("Chat settings")
    st.caption(f"Model: `{model}`")
    st.caption(f"Ollama endpoint: `{base_url}`")
    st.button(
        "Clear conversation",
        icon=":material/delete:",
        on_click=clear_chat,
        disabled=not st.session_state.messages,
        key="clear_chat",
    )

messages: list[ChatCompletionMessageParam] = st.session_state.messages
for message in messages:
    role = message["role"]
    content = message.get("content")
    if role in ("user", "assistant") and isinstance(content, str):
        with st.chat_message(role):
            st.markdown(content)

if prompt := st.chat_input("Ask your local model a question", key="chat_prompt"):
    messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(stream_response(messages))
        except OpenAIError as error:
            st.error(f"Could not get a response from Ollama: {error}")
        else:
            messages.append({"role": "assistant", "content": answer})
