from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from pathlib import Path

def load_document(file_path):
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext in [".doc", ".docx"]:
        loader = Docx2txtLoader(file_path)
    else:
        print(f"Sorry, this file type is not supported: {ext}")
        return []
    documents = loader.load()
    return documents

if __name__ == "__main__":
    pdf_docs = load_document("sample.pdf")
    print(f"Total pages loaded : {len(pdf_docs)}")
    for i, doc in enumerate(pdf_docs):
        print(f"\n--- Page {i+1} ---")
        print(f"Text preview : {doc.page_content[:200]}")
        print(f"Metadata     : {doc.metadata}")

        print("\n===== Testing DOCX =====")
    docx_docs = load_document("sample.docx")
    print(f"Total pages loaded : {len(docx_docs)}")
    for i, doc in enumerate(docx_docs):
        print(f"\n--- Page {i+1} ---")
        print(f"Text preview : {doc.page_content[:200]}")
        print(f"Metadata     : {doc.metadata}")