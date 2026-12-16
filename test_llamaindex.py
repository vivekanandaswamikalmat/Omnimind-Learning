from llama_index.core import VectorStoreIndex, Document, Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from pypdf import PdfReader

PDF_PATH = "letter_of_offer.pdf"  # <-- change this to your actual filename

Settings.llm = Ollama(model="llama3.2:3b", request_timeout=120.0)
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")

# Extract text ourselves using pypdf (known to work on this file)
reader = PdfReader(PDF_PATH)
full_text = "\n".join(page.extract_text() for page in reader.pages)
print(f"Extracted {len(full_text)} characters")

# Wrap as a LlamaIndex Document
documents = [Document(text=full_text)]

index = VectorStoreIndex.from_documents(documents)
print("Index built")

query_engine = index.as_query_engine(similarity_top_k=6)

question = input("\nAsk a question about the PDF: ")
response = query_engine.query(question)

print("\n--- Answer ---")
print(response)

print("\n--- Retrieved source chunks ---")
for node in response.source_nodes:
    print(f"(score: {node.score:.4f}) {node.text[:150]}...")
