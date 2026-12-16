import requests
import numpy as np

def get_embedding(text):
    response = requests.post(
        "http://localhost:11434/api/embeddings",
        json={"model": "nomic-embed-text", "prompt": text}
    )
    return np.array(response.json()["embedding"])

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Three sentences: two related, one unrelated
sentence1 = "I spent 500 rupees on groceries yesterday."
sentence2 = "My grocery bill was five hundred rupees."
sentence3 = "The weather in Bangalore is pleasant today."

e1 = get_embedding(sentence1)
e2 = get_embedding(sentence2)
e3 = get_embedding(sentence3)

print("Embedding vector length:", len(e1))
print("Similarity (1 vs 2 - related):", cosine_similarity(e1, e2))
print("Similarity (1 vs 3 - unrelated):", cosine_similarity(e1, e3))
