import chromadb
import requests

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="test_collection")

def get_embedding(text):
    response = requests.post(
        "http://localhost:11434/api/embeddings",
        json={"model": "nomic-embed-text", "prompt": text}
    )
    return response.json()["embedding"]

documents = [
    "I spent 500 rupees on groceries yesterday.",
    "The weather in Bangalore is pleasant today.",
    "My rent payment of 15000 rupees was deducted.",
    "I watched a movie with friends over the weekend.",
    "Electricity bill this month was 1200 rupees."
]

for i, doc in enumerate(documents):
    collection.add(
        ids=[f"doc_{i}"],
        embeddings=[get_embedding(doc)],
        documents=[doc]
    )

query = "How much did I spend on bills?"
query_embedding = get_embedding(query)

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

print(f"Query: {query}\n")
print("Top matches:")
for doc, distance in zip(results["documents"][0], results["distances"][0]):
    print(f"  ({distance:.4f}) {doc}")
