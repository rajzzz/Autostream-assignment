from langgraph.graph import StateGraph, END
from src.state import AgentState
from src.nodes import intent_classifier_node, lead_capture_node, tool_execution_node, rag_node, generate_greeting_node

# 1. Initialize Graph
workflow = StateGraph(AgentState)

# 2. Add Nodes
workflow.add_node("classifier", intent_classifier_node)
workflow.add_node("rag", rag_node)
workflow.add_node("lead_capture", lead_capture_node)
workflow.add_node("tool_executor", tool_execution_node)
workflow.add_node("greeting", generate_greeting_node)

# 3. Define Edges (The Logic Flow)
workflow.set_entry_point("classifier")

# Conditional Logic for Router
def route_intent(state):
    intent = state["current_intent"]
    if intent == "greeting":
        return "greeting"
    elif intent == "inquiry":
        return "rag"
    elif intent == "high_intent":
        return "lead_capture"

workflow.add_conditional_edges(
    "classifier",
    route_intent,
    {
        "greeting": "greeting", 
        "rag": "rag",
        "lead_capture": "lead_capture"
    }
)

# Logic for Lead Capture Loop
def check_slots(state):
    # If lead is marked captured in this turn, we are done
    if state.get("lead_captured"):
        return "tool_executor"
    
    # If slots are still missing (lead_captured is False but we are in this node),
    # it means we just asked a question. We end the turn to wait for user input.
    return END 

workflow.add_conditional_edges(
    "lead_capture",
    check_slots,
    {
        "tool_executor": "tool_executor",
        END: END
    }
)

workflow.add_edge("tool_executor", END)
workflow.add_edge("rag", END)
workflow.add_edge("greeting", END)

# 4. Compile
app = workflow.compile()
