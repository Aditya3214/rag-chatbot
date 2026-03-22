from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from loader import load_document

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    return chunks


def get_embedding_model():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return embeddings


# --- Test it ---
if __name__ == "__main__":

    print("===== Step 1: Load document =====")
    docs = load_document("sample.pdf")
    print(f"Pages loaded: {len(docs)}")

    print("\n===== Step 2: Split into chunks =====")
    chunks = split_documents(docs)
    print(f"Total chunks created : {len(chunks)}")
    print(f"\n--- Chunk 1 ---")
    print(f"Text    : {chunks[0].page_content}")
    print(f"Metadata: {chunks[0].metadata}")
    print(f"\n--- Chunk 2 ---")
    print(f"Text    : {chunks[1].page_content}")

    print("\n===== Step 3: Load embedding model =====")
    print("Loading model... (first time downloads ~90MB, be patient)")
    model = get_embedding_model()
    print("Model loaded!")

    print("\n===== Step 4: Test embeddings =====")
    from sentence_transformers import SentenceTransformer
    import numpy as np

    test_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    v1 = test_model.encode("RAG reduces hallucinations")
    v2 = test_model.encode("AI grounding in context")
    v3 = test_model.encode("I love eating pizza")

    def cosine_similarity(a, b):
        return round(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))), 3)

    print(f"Vector size                        : {len(v1)}")
    print(f"RAG vs AI grounding (similar)      : {cosine_similarity(v1, v2)}")
    print(f"RAG vs pizza (different)           : {cosine_similarity(v1, v3)}")