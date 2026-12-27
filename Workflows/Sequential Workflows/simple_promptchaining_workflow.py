import os
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict
load_dotenv()


model = ChatGoogleGenerativeAI(model=os.getenv("LLM_MODEL"))


class BlogState(TypedDict):
    topic : str
    outline : str
    blog : str
    evaluation_score : float


def get_outline(state: BlogState) -> BlogState:
    topic = state["topic"]
    prompt = f"Generate an Outline for a Blog on the topic: {topic}"
    response = model.invoke(prompt)
    state["outline"] = response.text if hasattr(response, "text") else response.content
    return state


def get_blog(state: BlogState) -> BlogState:
    outline = state["outline"]
    topic = state["topic"]
    prompt = f"Generate a Blog on the topic {topic }according to the outline: {outline}"
    response = model.invoke(prompt)
    state["blog"] = response.text if hasattr(response, "text") else response.content
    return state

def get_score(state: BlogState) -> BlogState:
    blog = state["blog"]
    outline = state["outline"]
    prompt = f"Give a Score between 1-10 on the Blog: {blog}. according to the outline {outline}"
    response = model.invoke(prompt)
    state["evaluation_score"] = response.text if hasattr(response, "text") else response.content
    return state



graph = StateGraph(BlogState)

graph.add_node("outline", get_outline)
graph.add_node("blog", get_blog)
graph.add_node("score", get_score)

graph.add_edge(START, "outline")
graph.add_edge("outline", "blog")
graph.add_edge("blog", "score")
graph.add_edge("score", END)


workflow = graph.compile()

final_state = workflow.invoke({"topic": "RAG"})

print(final_state)