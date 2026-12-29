import os
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv
from typing import Literal, TypedDict
from pydantic import BaseModel, Field

load_dotenv()


class EvaluationScehma(BaseModel):
    evaluation : Literal["approved", "needs_improvement"]
    feedback : str = Field(..., description="Improvement Suggestions for the Tweet.")


class PostState(TypedDict):
    topic : str
    tweet : str
    evaluation : str
    feedback : str
    iteration_no : int
    max_iterations : int


def create_tweet(state: PostState):
    messages = [SystemMessage(content="You are a Personalized Tweet generator for X platform."),
                HumanMessage(content=f"""Here is a topic given: {state['topic']} \n Create a tweet for X on this topic by following these constraints:\n
    1. Post must me under 400 characters.
    2. Must be unique and authentic.
    3. Use daily life english.
    4. Don't use any slang words. 
    """)]

    output = model.invoke(messages)
    tweet = output.text if hasattr(output, "text") else output.content
    return {"tweet": tweet}


def evaluate_tweet(state: PostState):
    messages = [SystemMessage(content="You are a ruthless and honest Tweet evaluator for X platform."),
                HumanMessage(content=f"""Evalutate the following tweet:\n
                {state['tweet']}

            Based on the constraints:\n
            1. Freshness and Originality
            2. Humanized and Unique
            3. Uses Normal English language
            4. Dont uses any bad or slang words
            5. Under 400 characters\n

            Response in Strucutured formate:
            evalutation: "approved" or "needs_improvement"
            feedback: One paragraph explaining what to improve

    """)]

    response = structured_model.invoke(messages)
    return {"evaluation": response.evaluation, "feedback": response.feedback}


def optimize_tweet(state: PostState):
    messages = [SystemMessage(content="You are personalized tweets optimizer."),
                HumanMessage(content=f"""Optimize the post based on the following feedback:\n
                {state["feedback"]}\n,
            Topic: {state['topic']}\n,
            Original Tweet: {state['tweet']}
    """)]

    output = model.invoke(messages)
    optimized_tweet = output.text if hasattr(output, "text") else output.content
    iteration = state["iteration_no"] + 1
    return {"tweet": optimized_tweet, "iteration_no": iteration}


def check_tweet(state: PostState):
    evaluation = state["evaluation"]
    if evaluation == "approved" or state["iteration_no"] >= state["max_iterations"]:
        return 'approved'
    else:
        return "needs_improvement"


model = ChatGoogleGenerativeAI(model=os.getenv("LLM_MODEL"))
structured_model = model.with_structured_output(EvaluationScehma)


graph = StateGraph(PostState)

graph.add_node("create_tweet", create_tweet)
graph.add_node("evaluate_tweet", evaluate_tweet)
graph.add_node("optimize_tweet", optimize_tweet)


graph.add_edge(START, "create_tweet")
graph.add_edge("create_tweet", "evaluate_tweet")
graph.add_conditional_edges("evaluate_tweet", check_tweet, {"approved": END, "needs_improvement": "optimize_tweet"})
graph.add_edge("optimize_tweet", "evaluate_tweet")

workflow = graph.compile()

ans = workflow.invoke({"topic": "Artificial Intelligence", "iteration_no": 1, "max_iterations": 5})
print(ans)