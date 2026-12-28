from langgraph.graph import StateGraph, START, END
from typing import TypedDict


class BatsmanState(TypedDict):
    runs : int
    balls : int
    fours : int
    sixes : int
    sr : float
    bpb : float
    boundary_percent : float


def calculate_sr(state: BatsmanState):
    sr = (state['runs']/state["balls"])*100
    return {"sr" : sr} # we send partial update in parallel workflows we can also do it in sequential, its better then returning complete state

def calculate_bpb(state: BatsmanState):
    bpb = (state["balls"])/(state["fours"]+state["sixes"])
    return {"bpb" : bpb}

def calculate_boundary_percent(state: BatsmanState):
    boundary_percent = ((state["fours"]*4 + state["sixes"]*6)/state["runs"])*100
    return {"boundary_percent" : boundary_percent}

def summary(state: BatsmanState):
    text = (
        f"Strike Rate: {state['sr']}\n"
        f"Boundary per Balls: {state['bpb']}\n"
        f"Boundary Percentage: {state['boundary_percent']}"
    )
    print(text)
    return {"summary": text}


graph = StateGraph(BatsmanState)

graph.add_node("calculate_sr", calculate_sr)
graph.add_node("calculate_bpb", calculate_bpb)
graph.add_node("calculate_boundary_percent", calculate_boundary_percent)
graph.add_node("summary", summary)


graph.add_edge(START, "calculate_sr")
graph.add_edge(START, "calculate_bpb")
graph.add_edge(START, "calculate_boundary_percent")

graph.add_edge("calculate_sr", "summary")
graph.add_edge("calculate_bpb", "summary")
graph.add_edge("calculate_boundary_percent", "summary")

graph.add_edge("summary", END)


workflow = graph.compile()

workflow.invoke({"runs": 90, "balls": 45, "fours": 12, "sixes": 2})