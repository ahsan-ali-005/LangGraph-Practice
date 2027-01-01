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
        st.text(message["content"])


user_message = st.chat_input("Ask here")


if user_message:
    st.session_state["message_history"].append({"role": "user", "content": user_message})
    with st.chat_message("user"):
        st.text(user_message)

    response = chatbot.invoke({"messages": [HumanMessage(content=user_message)]}, config=CONFIG)

    reply = response["messages"][-1].content[0]["text"]

    st.session_state["message_history"].append({"role": "assistant", "content": reply})

    with st.chat_message("assistant"):
        st.text(reply)