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


while True:
    
    user_message = input("User: ")

    if user_message.lower().strip() in ("exit", "bye", "quit"):
        break

    config = {"configurable" : {"thread_id": "thread-1"}}
    response = chatbot.invoke({"messages" : [HumanMessage(content=user_message)]}, config=config)
    print("AI: ", response["messages"][-1].content[0]["text"])


print(chatbot.get_state(config=config)) # gives complete state of given thread_id
print("\n *******\n")
print(chatbot.get_state_history(config=config)) # gives generator of all checkpointers
for state in chatbot.get_state_history(config=config): # accessing state at each level shows in descending order
    print(state)