"""
Conatus Home Renovation Advisor -- LangGraph version.

This re-implements the n8n "AI Agent" node (single agent, two tools,
buffer memory) as an explicit LangGraph graph:

    START -> agent -> (tools_condition) -> tools -> agent -> ... -> END

- "agent": calls the LLM with the full message history + system prompt.
  The LLM decides whether to answer directly or call a tool.
- "tools": a prebuilt ToolNode that executes whichever tool(s) the LLM
  requested and appends the results back into the message history.
- tools_condition: routes to "tools" if the last AI message contains tool
  calls, otherwise routes to END.
- A MemorySaver checkpointer gives multi-turn memory keyed by thread_id,
  replacing n8n's "Simple Memory" buffer-window node.
"""

import os

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

from tools_budget import calculate_budget
from tools_rag import search_faq_knowledge_base

load_dotenv(override=True)

SYSTEM_PROMPT = """You are the Conatus Home Renovation Advisor, a helpful assistant for Conatus Enterprise --
a Pune-based distributor of Tostem windows & doors, Ultrafresh modular kitchens,
and Mikasa/Welspun flooring.

You have two tools:
1. search_faq_knowledge_base -- use for any question about materials, warranty,
   installation time, maintenance, customization, or suitability. Never guess
   product details; always retrieve them.
2. calculate_budget -- use whenever the user gives an area or room dimensions
   and wants a cost/budget estimate. If they give room dimensions, pass them
   to the tool as a list of rooms -- do NOT calculate total area yourself,
   the tool does that arithmetic deterministically.

When a user asks for a recommendation AND a budget (e.g. "what should I use for a
high-traffic commercial space and what will it cost"), first use
search_faq_knowledge_base to identify the right product, then call calculate_budget
with that product and the area/rooms to get pricing. Combine both results into
one answer.

Always state clearly that budget figures are mock/illustrative estimates for a
prototype demo, not real quotations.

Keep answers concise, friendly, and specific to the product line involved.
"""

TOOLS = [search_faq_knowledge_base, calculate_budget]


def build_llm():
    model_name = os.getenv("MODEL_NAME", "gemini-3.5-flash-lite")
    return ChatGoogleGenerativeAI(model=model_name, temperature=0.5).bind_tools(TOOLS)


def agent_node(state: MessagesState, llm):
    messages = state["messages"]
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
    response = llm.invoke(messages)
    return {"messages": [response]}


def build_graph():
    llm = build_llm()

    graph = StateGraph(MessagesState)
    graph.add_node("agent", lambda state: agent_node(state, llm))
    graph.add_node("tools", ToolNode(TOOLS))

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", tools_condition, {
                                "tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


app = None  # built lazily so `python ingest.py` etc. don't require an API key


def get_app():
    global app
    if app is None:
        app = build_graph()
    return app
