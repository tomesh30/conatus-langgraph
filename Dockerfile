# =============================================================================
# Conatus Home Renovation Advisor -- Dockerfile
# =============================================================================
#
# WHAT THIS BUILDS
# -----------------
# A single image that can run EITHER the API (api.py / uvicorn) or the CLI
# (main.py) -- Render will always run the API (see CMD at the bottom), but
# locally you can override the command to run the CLI instead for testing.
#
# WHY ingest.py RUNS DURING THE BUILD, NOT AT CONTAINER STARTUP
# -----------------------------------------------------------------
# ingest.py downloads the sentence-transformers embedding model and builds
# the FAISS index from data/knowledge_base.md. Running it here, as a build
# step, "bakes" the finished vectorstore/ folder into the image itself.
#
# The alternative -- running ingest.py when the container starts -- would
# mean every cold start (a free-tier Render instance spinning back up after
# sleeping) re-downloads the embedding model and rebuilds the index from
# scratch, adding real startup latency on every wake-up. Baking it into the
# image means the container starts instantly ready to serve requests.
#
# The trade-off: if you edit data/knowledge_base.md, you must rebuild the
# image (a normal `git push` triggers this on Render) for the change to
# take effect -- it will NOT pick up a knowledge-base edit on its own at
# runtime. Worth being able to say this trade-off out loud if asked.
#
# WHY python:3.11-slim
# ----------------------
# A full Python image includes a lot of OS tooling this project never
# uses; slim keeps the image smaller and the build faster, while still
# having apt available for the one system library (build-essential for
# faiss-cpu's occasional native-build fallback) some dependencies need.
# =============================================================================

FROM python:3.11-slim

# Prevents Python from writing .pyc files and buffering stdout/stderr --
# the latter matters so `docker logs` / Render's log viewer show prints
# and uvicorn's own log lines in real time, not in delayed batches.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System packages some wheels occasionally need to build from source.
# Installed and then its apt cache removed in the same layer to avoid
# bloating the image with package-manager metadata it no longer needs.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy ONLY requirements.txt first, before the rest of the code. Docker
# caches each instruction as a layer; as long as requirements.txt doesn't
# change, this layer (the slowest step -- torch/sentence-transformers are
# large) is reused on every rebuild instead of re-running pip install
# every time you edit, say, tools_budget.py.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Now copy the rest of the project.
COPY . .

# Bake the vector store into the image -- see the module docstring above
# for why this happens at build time, not at container startup.
RUN python ingest.py

# Render sets $PORT itself; 8000 is just the local-default fallback for
# `docker run` without that variable set.
ENV PORT=8000
EXPOSE 8000

# Shell form (not exec-array form) specifically so ${PORT} is substituted
# by the shell at container start -- Render injects PORT as an env var at
# runtime, which an exec-form CMD can't expand.
CMD uvicorn api:app --host 0.0.0.0 --port ${PORT}
