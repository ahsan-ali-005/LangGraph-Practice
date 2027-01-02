import uuid
import streamlit as st
from langchain_core.messages import HumanMessage
from backend import chatbot


def get_thread_id() -> str:
    return str(uuid.uuid4())


def add_thread(thread_id: str) -> None:
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat() -> None:
    thread_id = get_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def load_conversation(thread_id: str):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])

def extract_text(content):
    if isinstance(content, str):
        return content

    elif isinstance(content, list):
        text = ""

        for part in content:
            if isinstance(part, str):
                text += part

            elif isinstance(part, dict) and part.get("type") == "text":
                text += part.get("text", "")

        return text

    return ""


if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = get_thread_id()

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = []

add_thread(st.session_state["thread_id"])

st.sidebar.title("LangGraph Chatbot")
if st.sidebar.button("New Chat", key="new_chat_btn"):
    reset_chat()
    st.rerun()

st.sidebar.header("My Conversations")

for thread_id in st.session_state["chat_threads"][::-1]:
    if st.sidebar.button(str(thread_id), key=f"thread_{thread_id}"):
        st.session_state["thread_id"] = thread_id
        messages = load_conversation(thread_id)
        temp_messages = []
        for message in messages:

            if isinstance(message, HumanMessage):
                role = "user"
            elif message.type == "ai":
                role = "assistant"
            else:
                continue

            content = extract_text(message.content)
            if content:
                temp_messages.append({"role": role, "content": content})
                
        st.session_state["message_history"] = temp_messages


CONFIG = {"configurable": {"thread_id": st.session_state["thread_id"]}}

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_message = st.chat_input("Ask here")


def text_chunks(prompt: str, config: dict):
    for message_chunk, _metadata in chatbot.stream(
        {"messages": [HumanMessage(content=prompt)]},
        config=config,
        stream_mode="messages",
    ):
        content = message_chunk.content

        if isinstance(content, str):
            yield content
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    yield part.get("text", "")


if user_message:
    st.session_state["message_history"].append({"role": "user", "content": user_message})

    with st.chat_message("user"):
        st.write(user_message)

    with st.chat_message("assistant"):
        reply = st.write_stream(text_chunks(user_message, CONFIG))

    st.session_state["message_history"].append({"role": "assistant", "content": reply})