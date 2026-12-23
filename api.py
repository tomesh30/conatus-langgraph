"""
=============================================================================
 Conatus Home Renovation Advisor -- FastAPI wrapper
=============================================================================

WHAT THIS FILE DOES
--------------------
Everything in agent.py / tools_budget.py / tools_rag.py is just a Python
object: a compiled LangGraph graph (`get_app()` returns it) that you can
call with `.invoke(...)` or `.stream(...)`. That's fine for the CLI in
main.py, but a CLI can't be deployed or called from a website/app.

This file puts an HTTP layer in front of that same graph, using FastAPI.
It does NOT change the agent's logic at all -- no new tools, no new
routing, nothing about agent.py changes. All this file does is:

    1. Accept an HTTP request (a JSON body with a message + optional
       thread_id).
    2. Call the exact same `get_app().invoke(...)` you already use in
       main.py.
    3. Return the result as JSON (or, for /chat/stream, as a live stream
       of each step, instead of the one lump of output at the end).

If you can already explain agent.py (the graph, the tools, the routing),
you already understand 90% of what matters here. This file is the
"delivery mechanism" -- the part that makes the agent reachable from a
browser, Postman, or a frontend -- not new agent behavior.


HOW TO RUN IT LOCALLY
----------------------
    pip install -r requirements.txt   # now includes fastapi + uvicorn
    uvicorn api:app --reload --port 8000

Then either:
    - open http://localhost:8000/docs for FastAPI's auto-generated,
      interactive Swagger UI (built entirely from the Pydantic models and
      docstrings below -- a good thing to screen-share in an interview,
      since you didn't have to write it by hand), or
    - curl it directly:

        curl -X POST http://localhost:8000/chat \\
          -H "Content-Type: application/json" \\
          -d '{"message": "Are Welspun floors water-resistant?"}'

The JSON response includes a `thread_id`. Send that same thread_id back
on your next request to continue the same conversation (same mechanism
as `main.py`'s `config = {"configurable": {"thread_id": ...}}` -- a web
client just can't keep a Python variable alive between requests the way
a CLI loop can, so the thread_id has to travel in the request/response
bodies instead).


WHY A SEPARATE FILE FROM agent.py (worth being able to say out loud)
----------------------------------------------------------------------
Separation of concerns: agent.py is "what the agent does" (graph, tools,
prompt) and is UI-agnostic -- it doesn't know or care whether it's being
called from a CLI, a web API, or a test script. api.py is "how the
outside world reaches it" -- HTTP concerns only (request/response shapes,
status codes, CORS, streaming). main.py (the CLI) and api.py (the web
API) are two different "front doors" onto the exact same agent.py, which
is itself unchanged by adding this file. This is the same separation your
Product Catalog REST API project has between its database/model layer
and its FastAPI route layer -- same principle, applied to an agent
instead of a CRUD resource.


A NOTE ON RESPONSE CONTENT SHAPE (Gemini-specific gotcha)
-----------------------------------------------------------
`agent.py` now uses `ChatGoogleGenerativeAI` (Gemini). Most LangChain chat
models put the full reply in `message.content` as a plain string, but
Gemini sometimes returns `content` as a LIST of content blocks (dicts with
a "type"/"text" shape) instead of a single string -- `main.py`'s
`extract_chunk_text()` already handles this for the streaming CLI case.
This file reuses the exact same helper so `/chat`'s JSON response is
always a clean string, never a raw Python list leaking into the API
response. If you swap back to an OpenAI/Groq model later, this helper is
a no-op passthrough for those (they always return a plain string), so
nothing else needs to change.


WHY THE /chat ENDPOINT CAN TAKE SEVERAL SECONDS (and what to say about it)
-----------------------------------------------------------------------------
A typical CRUD endpoint (like your Product Catalog API) does one database
query and returns in milliseconds. This endpoint can trigger 2-3 LLM API
round-trips internally (reasoning -> tool call -> reasoning -> maybe
another tool call -> final answer), each taking on the order of a second
or more. That's a meaningful, honest difference to flag if asked "how
would you scale this" -- the answer isn't "add more servers" the way it
might be for a CRUD API, it's about LLM call latency, which load-balancing
alone doesn't fix. The /chat/stream endpoint below is one mitigation: it
lets a client show partial progress instead of a long silent wait.


WHY recursion_limit=8 (matches main.py)
------------------------------------------
LangGraph's default recursion limit is high enough to loop for a long
time if something goes wrong (e.g. the LLM keeps calling a tool instead
of answering). Capping it low and explicit -- the same value main.py
uses -- means a misbehaving request fails fast with a clear error instead
of hanging an HTTP connection open while burning LLM API calls.


DEPLOYMENT NOTES
-----------------
- Needs the same .env variables as the CLI version: GOOGLE_API_KEY (or
  GROQ_API_KEY / OPENAI_API_KEY if you've swapped providers) and the
  `vectorstore/` folder (built by `python ingest.py`) must exist alongside
  this file -- `ingest.py` must have been run at least once before the
  server starts, locally or on the host.
- `MemorySaver` (used in agent.py) is in-memory only -- fine for a demo,
  but on most hosting platforms (Render, Railway, etc.) each server
  restart or redeploy wipes all conversations. Mention this explicitly if
  asked about deploying this "for real" -- the fix is swapping in a
  SQLite- or Postgres-backed LangGraph checkpointer, which is a one-line
  change in agent.py's `build_graph()`, not a rewrite.
- CORS is left open (`allow_origins=["*"]`) for easy local testing. Before
  deploying somewhere a frontend will call this from, narrow it to that
  frontend's actual domain.
=============================================================================
"""

import json
import uuid
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from agent import get_app
from main import extract_chunk_text  # reused Gemini content-shape helper

RECURSION_LIMIT = 8  # kept identical to main.py -- see docstring above

# -----------------------------------------------------------------------
# FastAPI app setup
# -----------------------------------------------------------------------
app = FastAPI(
    title="Conatus Home Renovation Advisor API",
    description=(
        "HTTP wrapper around a LangGraph tool-calling agent that answers "
        "product questions (via RAG) and gives budget estimates (via a "
        "deterministic calculator tool)."
    ),
    version="1.0.0",
)

# Open CORS for local development / demoing from any frontend origin.
# Narrow this to your actual frontend's domain before a real deployment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------------------------------------------------
# Request / response schemas
# -----------------------------------------------------------------------
# These Pydantic models do double duty: FastAPI uses them to validate
# incoming requests AND to auto-generate the /docs Swagger page, so the
# `description=` fields below aren't just comments -- they show up in the
# live API documentation.


class ChatRequest(BaseModel):
    message: str = Field(..., description="The user's message to the agent.")
    thread_id: Optional[str] = Field(
        default=None,
        description=(
            "Conversation/session id. Omit on the first message of a new "
            "conversation -- the server will generate one and return it. "
            "Send the same id back on every follow-up message to keep "
            "the agent's memory of earlier turns in this conversation."
        ),
    )


class ChatResponse(BaseModel):
    reply: str = Field(..., description="The agent's final natural-language answer.")
    thread_id: str = Field(
        ..., description="Echo this back on your next request to continue this conversation."
    )
    tools_used: List[str] = Field(
        default_factory=list,
        description=(
            "Which tool(s) the agent called while producing this reply "
            "(e.g. ['search_faq_knowledge_base'], or both tools for a "
            "combined recommendation+budget query). Useful for debugging "
            "and for the same kind of routing check as tests/eval_routing.py."
        ),
    )


# -----------------------------------------------------------------------
# Helper: extract which tools fired, from the full message history
# -----------------------------------------------------------------------
def _tools_used(messages) -> List[str]:
    """Scan the graph's message history for AIMessage tool_calls.

    This is the same technique tests/eval_routing.py uses to verify
    routing -- reused here so the API response can tell a caller (or you,
    while demoing) which tool(s) actually fired, not just the final text.
    """
    used = []
    for m in messages:
        if isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                if tc["name"] not in used:
                    used.append(tc["name"])
    return used


# -----------------------------------------------------------------------
# Health check -- standard for any deployed service, costs nothing to add
# -----------------------------------------------------------------------
@app.get("/health")
def health():
    """Liveness check for deployment platforms (Render/Railway/etc. ping
    this to confirm the service is up) and a quick manual sanity check."""
    return {"status": "ok"}


# -----------------------------------------------------------------------
# Main synchronous chat endpoint
# -----------------------------------------------------------------------
@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    Send one message to the agent and get back its complete final answer.

    Internally this is exactly:
        get_app().invoke({"messages": [HumanMessage(...)]}, config)
    i.e. the same call main.py makes in its REPL loop -- this endpoint
    just receives the message over HTTP instead of from input(), and
    returns the answer as JSON instead of printing it.
    """
    thread_id = request.thread_id or str(uuid.uuid4())
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
    }

    try:
        result = get_app().invoke(
            {"messages": [HumanMessage(content=request.message)]}, config=config
        )
    except Exception as exc:
        # Surface a clean 500 instead of leaking a raw stack trace to the
        # client. In a real deployment you'd also log `exc` server-side.
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}")

    final_message = result["messages"][-1]
    reply_text = extract_chunk_text(final_message.content) or str(final_message.content)

    return ChatResponse(
        reply=reply_text,
        thread_id=thread_id,
        tools_used=_tools_used(result["messages"]),
    )


# -----------------------------------------------------------------------
# Streaming chat endpoint -- shows the agent's reasoning trace live
# -----------------------------------------------------------------------
@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    """
    Same as /chat, but streams each step of the agent's work as it happens
    (Server-Sent Events) instead of waiting for the whole multi-tool-call
    loop to finish before responding.

    This is the same `get_app().stream(...)` call used for debugging in
    the usage guide (Part 1.5) and for the token-by-token CLI output in
    main.py -- wrapped here so a frontend can show live progress
    ("searching knowledge base...", "calculating budget...") instead of a
    long blank wait, which matters here specifically because a combined
    query can take several LLM round-trips (see the module docstring
    above).

    Each streamed line is a JSON object, one of:
        {"type": "tool_call",   "tool": "<name>", "args": {...}}
        {"type": "tool_result", "tool": "<name>", "result": "..."}
        {"type": "token",       "text": "..."}            (partial answer text)
        {"type": "final",       "reply": "...", "thread_id": "..."}
    """
    thread_id = request.thread_id or str(uuid.uuid4())
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
    }

    def event_stream():
        final_text_parts: List[str] = []
        try:
            # stream_mode="messages" yields (message, metadata) pairs as
            # tokens are generated -- the same mode main.py uses for its
            # live token-by-token printing. We additionally forward
            # tool_call / tool_result events so a frontend can show which
            # step the agent is on, not just the text as it's typed.
            for msg, metadata in get_app().stream(
                {"messages": [HumanMessage(content=request.message)]},
                config=config,
                stream_mode="messages",
            ):
                if metadata.get("langgraph_node") == "agent" and isinstance(msg, AIMessage):
                    if msg.tool_calls:
                        for tc in msg.tool_calls:
                            payload = {
                                "type": "tool_call",
                                "tool": tc["name"],
                                "args": tc["args"],
                            }
                            yield f"data: {json.dumps(payload)}\n\n"
                    else:
                        delta = extract_chunk_text(msg.content)
                        if delta:
                            final_text_parts.append(delta)
                            payload = {"type": "token", "text": delta}
                            yield f"data: {json.dumps(payload)}\n\n"

                elif isinstance(msg, ToolMessage):
                    payload = {
                        "type": "tool_result",
                        "tool": msg.name,
                        "result": msg.content,
                    }
                    yield f"data: {json.dumps(payload)}\n\n"

            final_payload = {
                "type": "final",
                "reply": "".join(final_text_parts),
                "thread_id": thread_id,
            }
            yield f"data: {json.dumps(final_payload)}\n\n"

        except Exception as exc:
            error_payload = {"type": "error", "message": str(exc)}
            yield f"data: {json.dumps(error_payload)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# -----------------------------------------------------------------------
# Local dev entrypoint (uvicorn api:app --reload is the usual way to run
# this, but `python api.py` works too, for a quick one-off check).
# -----------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
