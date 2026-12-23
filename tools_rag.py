"""
RAG tool: retrieves relevant chunks from the Conatus product knowledge base.
Mirrors the n8n "search_faq_knowledge_base" vector store tool.
"""

from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings

VECTORSTORE_DIR = "vectorstore"
_vectorstore = None


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        print("  [Loading embeddings & FAISS index...]")
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        _vectorstore = FAISS.load_local(
            VECTORSTORE_DIR, embeddings, allow_dangerous_deserialization=True
        )
        print("  [Vector store ready.]")
    return _vectorstore



@tool("search_faq_knowledge_base")
def search_faq_knowledge_base(query: str) -> str:
    """Search the Conatus product knowledge base (Tostem windows/doors,
    Ultrafresh modular kitchens, Mikasa/Welspun flooring) for details on
    materials, warranty, installation time, maintenance, customization, or
    suitability for a use case. Always use this before answering any
    product question -- never guess product specs.
    """
    vs = get_vectorstore()
    docs = vs.similarity_search(query, k=4)
    if not docs:
        return "No relevant information found in the knowledge base."
    return "\n\n---\n\n".join(d.page_content for d in docs)
