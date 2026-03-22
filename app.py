import streamlit as st
import os
from pathlib import Path
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from loader import load_document
from splitter_embedder import split_documents

# ── Constants ────────────────────────────────────────────
CHROMA_DIR    = "chroma_db"
EMBED_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL  = "phi3"
UPLOAD_DIR    = "uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)

# ── Page config ──────────────────────────────────────────
st.set_page_config(
    page_title="DocMind — RAG Chatbot",
    page_icon="🧠",
    layout="wide",
)

# ── Session state setup ──────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "docs_processed" not in st.session_state:
    st.session_state.docs_processed = False

# ── Helper functions ─────────────────────────────────────
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

def build_chain_from_docs(uploaded_files):
    all_chunks = []
    for uploaded_file in uploaded_files:
        save_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        docs   = load_document(save_path)
        chunks = split_documents(docs)
        all_chunks.extend(chunks)

    embeddings   = get_embeddings()
    vector_store = Chroma.from_documents(
        documents=all_chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )

    prompt_template = """You are a helpful assistant that answers questions
about documents. Use ONLY the context provided below to answer.
If the answer is not in the context, say:
"I could not find that information in the uploaded documents."

Context:
{context}

Question:
{question}

Answer:"""

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt_template,
    )

    llm = Ollama(model=OLLAMA_MODEL, temperature=0.1)

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 4}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )
    return chain

# ── UI: Title ────────────────────────────────────────────
st.title("🧠 DocMind — RAG Chatbot")
st.caption("Ask questions about your documents — powered by Phi-3 running locally")

# ── UI: Sidebar ──────────────────────────────────────────
with st.sidebar:
    st.header("📂 Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF or DOCX files",
        type=["pdf", "docx"],
        accept_multiple_files=True,
    )

    if st.button("⚡ Process Documents", use_container_width=True):
        if uploaded_files:
            with st.spinner("Reading, chunking and embedding documents..."):
                st.session_state.rag_chain     = build_chain_from_docs(uploaded_files)
                st.session_state.docs_processed = True
                st.session_state.chat_history   = []
            st.success(f"✅ {len(uploaded_files)} document(s) processed!")
        else:
            st.warning("Please upload at least one document first.")

    st.divider()
    st.header("⚙️ System Info")
    st.markdown(f"""
    - **LLM:** Phi-3 via Ollama
    - **Embeddings:** all-MiniLM-L6-v2
    - **Vector DB:** ChromaDB
    - **Mode:** 100% local
    - **Status:** {"🟢 Ready" if st.session_state.docs_processed else "🔴 Upload docs first"}
    """)

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

# ── UI: Chat area ────────────────────────────────────────
st.header("💬 Chat with your documents")

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_question = st.chat_input("Ask a question about your documents...")

if user_question:
    if not st.session_state.docs_processed:
        st.warning("⚠️ Please upload and process documents first!")
    else:
        st.session_state.chat_history.append({
            "role"    : "user",
            "content" : user_question,
        })
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result  = st.session_state.rag_chain({"query": user_question})
                answer  = result["result"]
                sources = result["source_documents"]

            source_pages = list({
                str(doc.metadata.get("page", "N/A"))
                for doc in sources
            })
            full_answer = answer
            if source_pages:
                full_answer += f"\n\n📎 *Sources: Page(s) {', '.join(source_pages)}*"

            st.markdown(full_answer)
            st.session_state.chat_history.append({
                "role"    : "assistant",
                "content" : full_answer,
            })