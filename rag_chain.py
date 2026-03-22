from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from vector_store import load_vector_store

def build_rag_chain():

    # Step 1 — Load vector store from disk
    print("Loading vector store...")
    vs = load_vector_store()

    # Step 2 — Build retriever
    retriever = vs.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )
    print("Retriever ready!")

    # Step 3 — Define the prompt template
    prompt_template = """You are a helpful assistant that answers questions
about documents. Use ONLY the context provided below to answer.
If the answer is not in the context, say:
"I could not find that information in the uploaded documents."
Do not use your own knowledge — only use the context.

Context:
{context}

Question:
{question}

Answer:"""

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt_template,
    )

    # Step 4 — Connect Ollama (Phi-3)
    print("Connecting to Ollama...")
    llm = Ollama(
        model="phi3",
        temperature=0.1,
    )
    print("Phi-3 connected!")

    # Step 5 — Build the full RAG chain
    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )
    print("RAG chain ready!")
    return rag_chain


# --- Test it ---
if __name__ == "__main__":

    print("===== Building RAG chain =====")
    chain = build_rag_chain()

    print("\n===== Ask your first question =====")
    question = "What is RAG and what problem does it solve?"
    print(f"Question: {question}")
    print("Thinking... (first response takes 20-30 seconds)")

    result = chain({"query": question})

    print(f"\nAnswer:\n{result['result']}")

    print("\n--- Sources used ---")
    for doc in result["source_documents"]:
        page = doc.metadata.get("page", "N/A")
        preview = doc.page_content[:100].replace("\n", " ")
        print(f"  Page {page}: {preview}...")