from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

def cosine_similarity(a, b):
    return round(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))), 3)

# Test 1 — nearly identical sentences
v1 = model.encode("The cat sat on the mat")
v2 = model.encode("A cat is sitting on a mat")
print(f"Nearly identical : {cosine_similarity(v1, v2)}")

# Test 2 — same topic different words
v3 = model.encode("Machine learning trains on data")
v4 = model.encode("AI models learn from datasets")
print(f"Same topic       : {cosine_similarity(v3, v4)}")

# Test 3 — completely unrelated
v5 = model.encode("Machine learning trains on data")
v6 = model.encode("I love eating pizza on weekends")
print(f"Unrelated        : {cosine_similarity(v5, v6)}")

# Test 4 — exact same sentence
v7 = model.encode("RAG retrieves documents")
v8 = model.encode("RAG retrieves documents")
print(f"Exact same       : {cosine_similarity(v7, v8)}")