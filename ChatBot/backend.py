import os
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver # for In-Memory (RAM)
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from dotenv import load_dotenv
load_dotenv()



model = ChatGoogleGenerativeAI(model=os.getenv("LLM_MODEL"))

class ChatbotState(TypedDict):
    messages : Annotated[list[BaseMessage], add_messages]

def chat_model(state: ChatbotState):
    response = model.invoke(state["messages"])
    return {"messages": [response]}


checkpointer = InMemorySaver()
graph =StateGraph(ChatbotState)

graph.add_node("chat_model", chat_model)

graph.add_edge(START, "chat_model")
graph.add_edge("chat_model", END)

chatbot = graph.compile(checkpointer=checkpointer)