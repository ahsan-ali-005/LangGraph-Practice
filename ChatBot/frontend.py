import streamlit as st
from langchain_core.messages import HumanMessage
from backend import chatbot
import uuid



if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = str(uuid.uuid4())

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

CONFIG = {"configurable": {"thread_id": st.session_state["thread_id"]}}


    
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.write(message["content"])


user_message = st.chat_input("Ask here")

def text_chunks():
    for message_chunk, metadata in chatbot.stream({"messages": [HumanMessage(content=user_message)]}, config=CONFIG, stream_mode="messages"):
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
        reply = st.write_stream(text_chunks())

    st.session_state["message_history"].append({"role": "assistant", "content": reply})