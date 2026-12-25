import functools

from langgraph.graph import END, StateGraph

import job_status
from nodes.extractor import extract_node, parse_fields_node
from nodes.indexer import indexing_node
from nodes.monitor import monitor_node, route_duplicate
from nodes.reporter import reporting_node
from a2a_nodes import business_validation_node_a2a, translate_node_a2a
from rag_rai import traced_node
from state import State


def status_node(step: str, node):
    @functools.wraps(node)
    def wrapper(state: dict) -> dict:
        job_status.start_step(step)
        try:
            result = node(state)
        except Exception as exc:
            job_status.fail_step(step, str(exc))
            raise
        job_status.complete_step(step)
        return result

    return wrapper


def build_graph(checkpointer):
    graph = StateGraph(State)

    # Each node is a timed step in the "Process Invoice" LangFuse trace (no-op when tracing is off).
    graph.add_node("check_duplicate", status_node("extract", traced_node("Duplicate Check", monitor_node, "guardrail")))
    graph.add_node("extract", status_node("extract", traced_node("Extraction", extract_node)))
    graph.add_node("parse_fields", status_node("extract", traced_node("Field Parsing", parse_fields_node)))
    graph.add_node("translate", status_node("translate", traced_node("Translation", translate_node_a2a)))
    graph.add_node("validate_business", status_node(
        "validate", traced_node("Business Validation", business_validation_node_a2a, "evaluator"),
    ))
    graph.add_node("report", status_node("recommend", traced_node("Reporting", reporting_node)))
    graph.add_node("index", status_node("recommend", traced_node("Indexing", indexing_node)))
    graph.add_conditional_edges("check_duplicate", route_duplicate, {"skip": END, "extract": "extract"})
    graph.add_edge("extract", "translate")
    graph.add_edge("translate", "parse_fields")
    graph.add_edge("parse_fields", "validate_business")
    graph.add_edge("validate_business", "report")
    graph.add_edge("report", "index")
    graph.add_edge("index", END)

    graph.set_entry_point("check_duplicate")

    return graph.compile(checkpointer=checkpointer)


def display_graph(app):
    print(app.get_graph().draw_ascii())
