import requests
import chromadb
from pypdf import PdfReader

PDF_PATH = "letter_of_offer.pdf"

def get_embedding(text):
    response = requests.post(
        "http://localhost:11434/api/embeddings",
        json={"model": "nomic-embed-text", "prompt": text}
    )
    return response.json()["embedding"]

def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return chunks

# 1. Extract text from PDF
reader = PdfReader(PDF_PATH)
full_text = "\n".join(page.extract_text() for page in reader.pages)
print(f"Extracted {len(full_text)} characters from {len(reader.pages)} pages")

# 2. Chunk it
chunks = chunk_text(full_text)
print(f"Split into {len(chunks)} chunks")

# 3. Embed and store in ChromaDB
client = chromadb.PersistentClient(path="./chroma_db_rag")
collection = client.get_or_create_collection(name="pdf_rag")

for i, chunk in enumerate(chunks):
    collection.add(
        ids=[f"chunk_{i}"],
        embeddings=[get_embedding(chunk)],
        documents=[chunk]
    )
print("Stored all chunks in ChromaDB")

# 4. Ask a question
question = input("\nAsk a question about the PDF: ")
query_embedding = get_embedding(question)

results = collection.query(query_embeddings=[query_embedding], n_results=6)
retrieved_chunks = results["documents"][0]

# 5. Build the augmented prompt
context = "\n\n---\n\n".join(retrieved_chunks)
prompt = f"""Answer the question using ONLY the context below. If the answer isn't in the context, say so.

Context:
{context}

Question: {question}

Answer:"""

# 6. Generate
response = requests.post(
    "http://localhost:11434/api/generate",
    json={"model": "llama3.2:3b", "prompt": prompt, "stream": False}
)

print("\n--- Answer ---")
print(response.json()["response"])
