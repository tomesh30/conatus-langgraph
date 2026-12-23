"""
Build the FAISS vector store from data/knowledge_base.md.

Run this once (and again any time the knowledge base changes, and once on
any new deployment host before api.py/main.py are started):

    python ingest.py
"""

from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

KB_PATH = "data/knowledge_base.md"
VECTORSTORE_DIR = "vectorstore"


def load_and_split():
    with open(KB_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("##", "section")]
    )
    section_docs = header_splitter.split_text(text)

    char_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = char_splitter.split_documents(section_docs)
    return chunks


def main():
    chunks = load_and_split()
    print(f"Loaded {len(chunks)} chunks from {KB_PATH}")

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(VECTORSTORE_DIR)
    print(f"Saved FAISS index to ./{VECTORSTORE_DIR}")


if __name__ == "__main__":
    main()
