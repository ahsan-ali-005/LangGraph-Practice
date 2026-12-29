import operator
import os
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Annotated, TypedDict

load_dotenv()

with open("essay.txt", "r") as f:
    essay = f.read()
    


class feedback(BaseModel):
    feedback : str = Field(description="Detailed Feedback for the essay.")
    score : float = Field(description="A Score between 1-10 based on the feedback", ge=0, le=10)


class AnalysisState(TypedDict):
    essay : str
    clarity_feedback : str
    language_feedback : str
    analysis_feedback : str
    overall_feedback : str
    individual_scores : Annotated[list[int], operator.add] # operator.add is a reducer function to merge scores of nodes
    avg_score : float

model = ChatGoogleGenerativeAI(model=os.getenv("LLM_MODEL"))
structured_model = model.with_structured_output(feedback)


def evaluate_language(state: AnalysisState):
    essay = state["essay"]
    prompt = f"Evaluate the language quality of the following essay and provide a feedback and score out of 10:\n {essay}"
    output = structured_model.invoke(prompt)
    return {"language_feedback" : output.feedback, "individual_scores" : [output.score] }

def evaluate_analysis(state: AnalysisState):
    essay = state["essay"]
    prompt = f"Give feedback on the given essay based on its depth of analysis:\n {essay}"
    output = structured_model.invoke(prompt)
    return {"analysis_feedback" : output.feedback, "individual_scores" : [output.score] } # must pass in list to add to individual_scores

def evaluate_thought(state: AnalysisState):
    essay = state["essay"]
    prompt = f"Give feedback on the given essay based on its Clarity of Thought:\n {essay}"
    output = structured_model.invoke(prompt)
    return {"clarity_feedback" : output.feedback, "individual_scores" : [output.score] }

def final_evaluation(state: AnalysisState):
    prompt = f"Based on the following feedbacks write a summary feedback:\n Language Feedback: {state["language_feedback"]} \n Clarity of Thought Feedback: {state["clarity_feedback"]} \n Depth of Analysis Feedback: {state["analysis_feedback"]}"
    response = model.invoke(prompt)
    overall_feedback = response.text if hasattr(response, "text") else response.content
    avg_score = sum(state["individual_scores"]) / len(state["individual_scores"])
    return {"overall_feedback" : overall_feedback, "avg_score" : avg_score}



graph = StateGraph(AnalysisState)

graph.add_node("evaluate_language", evaluate_language)
graph.add_node("evaluate_analysis", evaluate_analysis)
graph.add_node("evaluate_thought", evaluate_thought)
graph.add_node("final_evaluation", final_evaluation)


graph.add_edge(START, "evaluate_language")
graph.add_edge(START, "evaluate_analysis")
graph.add_edge(START, "evaluate_thought")
graph.add_edge("evaluate_language", "final_evaluation")
graph.add_edge("evaluate_analysis", "final_evaluation")
graph.add_edge("evaluate_thought", "final_evaluation")
graph.add_edge("final_evaluation", END)

workflow = graph.compile()

final_feedback = workflow.invoke({"essay" : essay})

print(f"Final Feedback: {final_feedback["overall_feedback"]}\n, Score: {final_feedback["avg_score"]}")