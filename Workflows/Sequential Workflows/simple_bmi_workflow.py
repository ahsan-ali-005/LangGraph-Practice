from langgraph.graph import StateGraph, START, END
from typing import TypedDict



# define state

class BMIState(TypedDict):
    weight: float
    height: float
    bmi: float
    label: str

#define node function , node function takes in state and returns state
def calculate_bmi(state : BMIState) -> BMIState:
    weight = state["weight"]
    height = state["height"]
    bmi = weight / (height ** 2)
    state["bmi"] = round(bmi, 2)

    return state

def label_bmi(state: BMIState) -> BMIState:
    bmi = state["bmi"]
    if bmi < 18.5:
        label = "Underweight"
    elif 18.5 <= bmi < 24.9:
        label = "Normal weight"
    elif 25 <= bmi < 29.9:
        label = "Overweight"
    else:
        label = "Obesity"
    
    state["label"] = label
    return state


# define graph , pass it state
graph = StateGraph(BMIState)

# add nodes to graph
graph.add_node("calculate_bmi", calculate_bmi)
graph.add_node("label_bmi", label_bmi)
# add edges to graph
graph.add_edge(START, "calculate_bmi")
graph.add_edge("calculate_bmi", "label_bmi")
graph.add_edge("label_bmi", END)

# compile the graph
workflow = graph.compile()

# execute the graph
final_state = workflow.invoke({"weight": 70, "height": 1.75})
print(final_state)