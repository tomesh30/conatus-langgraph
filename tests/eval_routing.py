"""
Minimal tool-routing eval.

This doesn't grade answer quality -- it checks the thing an interviewer
will actually ask about: "how do you know the agent picks the right tool?"

For each case we run one turn and check which tool(s) got called, by
inspecting the message history LangGraph returns.

Run with:  python tests/eval_routing.py
(needs an OPENAI_API_KEY and a built vectorstore -- see README)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import AIMessage, HumanMessage

from agent import get_app

CASES = [
    {
        "query": "Are Welspun floors water-resistant?",
        "expected_tools": {"search_faq_knowledge_base"},
    },
    {
        "query": "I have an 800 sq ft area, what would Mikasa Laminate cost?",
        "expected_tools": {"calculate_budget"},
    },
    {
        "query": (
            "My living room is 20x15 ft and bedroom is 12x10 ft. "
            "What would Welspun SPC cost for both?"
        ),
        "expected_tools": {"calculate_budget"},
    },
    {
        "query": (
            "Which flooring suits a high-traffic commercial space and what "
            "would 1000 sq ft cost?"
        ),
        "expected_tools": {"search_faq_knowledge_base", "calculate_budget"},
    },
    {
        "query": "What's the warranty on Tostem windows?",
        "expected_tools": {"search_faq_knowledge_base"},
    },
]


def tool_calls_used(messages):
    used = set()
    for m in messages:
        if isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                used.add(tc["name"])
    return used


def run():
    app = get_app()
    passed = 0

    for i, case in enumerate(CASES, 1):
        config = {"configurable": {"thread_id": f"eval-{i}"}}
        result = app.invoke(
            {"messages": [HumanMessage(content=case["query"])]}, config=config
        )
        used = tool_calls_used(result["messages"])
        ok = case["expected_tools"].issubset(used)
        passed += ok

        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {case['query']}")
        print(f"         expected >= {case['expected_tools']}, got {used}\n")

    print(f"{passed}/{len(CASES)} cases routed correctly")


if __name__ == "__main__":
    run()
