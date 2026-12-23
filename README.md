# Conatus Home Renovation Advisor — LangGraph (RAG + Tool-Calling Agent)

A Python/LangGraph re-implementation of an agentic AI prototype originally
built in n8n. The agent answers product questions over a RAG knowledge base
and produces deterministic budget estimates via a calculator tool, deciding
on its own which tool(s) a given query needs.

## Why this exists

The original was a no-code n8n workflow (chat trigger → AI Agent node → two
tool nodes → vector store). This repo ports the same logic into an explicit,
inspectable LangGraph graph, and fixes a design gap in the original along
the way (see "What changed from the n8n version" below).

## Architecture

```
          START
            |
            v
      ┌───────────┐
      │   agent   │  <- LLM decides: answer directly, or call a tool
      └─────┬─────┘
            │
     tools_condition
            │
   ┌────────┴────────┐
   │                 │
   v                 v
┌───────┐           END
│ tools │  <- runs whichever tool(s) the LLM requested
└───┬───┘
    │
    └──────► back to agent (loop until no more tool calls)
```

Two tools, bound to the LLM with structured (Pydantic) schemas:

- **`search_faq_knowledge_base`** — RAG tool. FAISS vector store over
  `data/knowledge_base.md` (product specs for Tostem windows/doors,
  Ultrafresh kitchens, Mikasa/Welspun flooring), embedded with
  `sentence-transformers/all-MiniLM-L6-v2` (local, no embedding API cost).
- **`calculate_budget`** — deterministic Python tool. Takes a product name
  and either a flat area or a list of rooms (length × width), and computes
  material cost + 5% wastage in code, not in the LLM.

Multi-turn memory is handled by LangGraph's `MemorySaver` checkpointer,
keyed by `thread_id` — the LangGraph equivalent of n8n's buffer-window
memory node.

## What changed from the n8n version

1. **Multi-room math moved fully into the tool.** The n8n system prompt
   told the LLM to "calculate total area yourself first" for multi-room
   queries before calling the calculator — which quietly reintroduces LLM
   arithmetic, the exact failure mode the tool was built to avoid. In this
   version, `calculate_budget` accepts a list of rooms directly and sums
   the area in Python. The LLM's only job is to extract structured room
   data from the text, never to do the math.
2. **Explicit graph instead of an agent "black box."** You can point at
   `agent.py` and show exactly how routing happens (`tools_condition`),
   which is a stronger interview answer than "the agent node decides."
3. **A small routing eval** (`tests/eval_routing.py`) — checks that the
   right tool(s) fire for 5 representative query types, including the
   RAG+calculator combined case. Not present in the original.

## Setup

```bash
python -m venv venv && source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env   # add your OPENAI_API_KEY
python ingest.py       # builds the FAISS index from data/knowledge_base.md
python main.py          # start chatting
```

To run the routing eval:

```bash
python tests/eval_routing.py
```

## Example interaction

```
You: I have an 800 sq ft area, what would Mikasa Laminate flooring cost?
Advisor: For 800 sq ft of Mikasa Laminate flooring, the estimated material
cost is ₹1,76,000, plus 5% wastage (₹8,800), for a total of ~₹1,84,800.
This is a mock estimate for demo purposes, not a real quotation.

You: My living room is 20x15 ft and bedroom is 12x10 ft — what would Welspun
SPC cost for both?
Advisor: Living room (300 sq ft) + bedroom (120 sq ft) = 420 sq ft total.
At Welspun SPC's mock rate, that's ~₹88,200 including 5% wastage. SPC is
a good fit here since it's the more dent-resistant of the two Welspun
options. Not a real quotation.
```

## Talking points for the interview

- **Why an explicit graph over a single prebuilt "agent" call:** you can
  reason about and unit-test each node, add new nodes (e.g. a guardrail or
  a human-approval step before a large budget quote) without restructuring
  the whole thing, and swap the LLM or memory backend independently.
- **Why RAG instead of hardcoding specs in the prompt:** the knowledge base
  grows over time (new products, updated warranty terms); RAG lets you
  update `data/knowledge_base.md` and re-run `ingest.py` without touching
  the agent or prompt.
- **Why a code tool for the calculator, not LLM math:** LLMs are
  unreliable at arithmetic, especially compounding operations
  (area × price × wastage); delegating to deterministic Python guarantees
  correct, auditable numbers every time, and the tool's JSON output is
  structured for easy formatting or downstream use (e.g. a PDF quote).
- **Known limitations, stated honestly:** prices are mocked and
  hardcoded in `tools_budget.py` rather than a DB/sheet; there's no
  lead-capture or CRM step; the eval set is small (5 cases) and checks
  routing only, not answer quality.

## Possible next steps (if asked "what would you add")

- Move `PRICING` to a small SQLite/Postgres table or Google Sheet.
- Add an `answer_quality` eval using an LLM-as-judge rubric, not just
  routing checks.
- Add a guardrail/confirmation node before returning a budget over a
  configurable threshold (shows awareness of agentic safety patterns).
- Swap `MemorySaver` for a persistent checkpointer (e.g. SQLite) so
  conversations survive a restart.
