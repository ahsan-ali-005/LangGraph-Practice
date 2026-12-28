import os
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import Literal, TypedDict
from pydantic import BaseModel

load_dotenv()


class SentimentSchema(BaseModel):
    sentiment : Literal["positive", "negative"]
    
class SentimentState(TypedDict):
    feedback : str
    sentiment : str
    reply : str


model = ChatGoogleGenerativeAI(model=os.getenv("LLM_MODEL"))
structured_model = model.with_structured_output(SentimentSchema)

def find_sentiment(state: SentimentState):
    feedback = state["feedback"]
    prompt = f"Based on the user feedback give sentiment from positive or negative. Feedback: {feedback}"
    sentiment = structured_model.invoke(prompt).sentiment
    return {"sentiment" : sentiment}

def get_positive_reply(state: SentimentState):
    return {"reply": "Thanks for your feedback. We appreciate you like our product."}

def get_negative_reply(state: SentimentState):
    return {"reply": "Sorry! We will work to improve it."}

def check_sentiment(state: SentimentState):
    if state["sentiment"] == "positive":
        return "get_positive_reply"
    else:
        return "get_negative_reply"


graph = StateGraph(SentimentState)

graph.add_node("find_sentiment", find_sentiment)
graph.add_node("get_negative_reply", get_negative_reply)
graph.add_node("get_positive_reply", get_positive_reply)

graph.add_edge(START, "find_sentiment")
graph.add_conditional_edges("find_sentiment", check_sentiment)

graph.add_edge("get_negative_reply", END)
graph.add_edge("get_positive_reply", END)

workflow = graph.compile()

ans = workflow.invoke({"feedback" : "its quality is too low. Not recommended."})
print(ans)