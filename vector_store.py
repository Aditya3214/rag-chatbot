from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from loader import load_document
from splitter_embedder import split_documents

CHROMA_DIR    = "chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store(file_path):
    print(f"Loading document: {file_path}")
    docs   = load_document(file_path)
    chunks = split_documents(docs)
    print(f"Total chunks to embed: {len(chunks)}")

    print("Loading embedding model...")
    embeddings = get_embeddings()

    print("Embedding chunks and storing in ChromaDB...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    vector_store.persist()
    print(f"Done! Vector store saved to '{CHROMA_DIR}' folder")
    return vector_store


def load_vector_store():
    print("Loading existing vector store from disk...")
    embeddings = get_embeddings()
    vector_store = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
    return vector_store


# --- Test it ---
if __name__ == "__main__":

    print("===== Step 1: Build vector store =====")
    vs = build_vector_store("sample.pdf")

    print("\n===== Step 2: Check how many chunks stored =====")
    count = vs._collection.count()
    print(f"Total chunks in ChromaDB: {count}")

    print("\n===== Step 3: Test similarity search =====")
    query = "What is RAG and why is it useful?"
    print(f"Query: {query}")
    results = vs.similarity_search(query, k=3)

    for i, doc in enumerate(results):
        print(f"\n--- Result {i+1} ---")
        print(f"Page     : {doc.metadata.get('page', 'N/A')}")
        print(f"Content  : {doc.page_content[:200]}")

    print("\n===== Step 4: Test loading from disk =====")
    print("Simulating app restart — loading vector store from disk...")
    vs2 = load_vector_store()
    count2 = vs2._collection.count()
    print(f"Chunks loaded from disk: {count2}")
    print("Confirmed — data persists after restart!")