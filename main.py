from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from images import images_node
from research import research_node, route_next, router_node
from schemas import State
from validate import save_node, validate_node
from writing import fanout, merge_content, orchestrator_node, worker_node


def build_app(checkpointer=None):
    g = StateGraph(State)
    for name, node in [("router", router_node), ("research", research_node),
                       ("orchestrator", orchestrator_node), ("worker", worker_node),
                       ("merge", merge_content), ("validate", validate_node),
                       ("illustrate", images_node), ("save", save_node)]:
        g.add_node(name, node)
    g.add_edge(START, "router")
    g.add_conditional_edges("router", route_next, ["research", "orchestrator"])
    g.add_edge("research", "orchestrator")
    g.add_conditional_edges("orchestrator", fanout, ["worker"])
    g.add_edge("worker", "merge")
    g.add_edge("merge", "validate")
    g.add_edge("validate", "illustrate")
    g.add_edge("illustrate", "save")
    g.add_edge("save", END)
    # The checkpointer keeps finished steps, so a failed run can resume.
    return g.compile(checkpointer=checkpointer)


app = build_app(InMemorySaver())
