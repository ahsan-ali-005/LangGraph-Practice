import os
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict
load_dotenv()


model = ChatGoogleGenerativeAI(model=os.getenv("LLM_MODEL"))


class QAState(TypedDict):
    question: str
    answer: str


def question_llm(state: QAState) -> QAState:
    question = state["question"]
    prompt = f"Answer the question in a short paragraph: {question}"
    response = model.invoke(prompt)
    state["answer"] = response.text if hasattr(response, "text") else response.content
    return state



graph = StateGraph(QAState)

graph.add_node("question_llm", question_llm)

graph.add_edge(START, "question_llm")
graph.add_edge("question_llm", END)

workflow = graph.compile()

final_state = workflow.invoke({"question": "What is Agentic AI?"})

print(final_state['answer'])