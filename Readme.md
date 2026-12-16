# RAG Bootcamp — Learning Notes (Project3: OmniMind Local)

A hands-on crash course in the concepts behind OmniMind Local: local LLM inference, embeddings, vector search, RAG, frameworks, and prompt guardrails. Built and tested directly on a Mac (Apple Silicon, 16GB RAM).

---

## Stage 1 — Running a Local LLM

**Concept:** Local inference means the model's weights live and run on your own machine instead of a remote server. Ollama packages quantized models and serves them via a local API (`localhost:11434`). Quantization compresses weight precision (e.g., 4-bit) to shrink model size and speed up inference with a small quality tradeoff.

**Setup:**
```bash
brew install ollama
ollama serve
ollama pull llama3.2:3b
ollama run llama3.2:3b
```

**Calling it from Python:**
```python
import requests

response = requests.post(
    "http://localhost:11434/api/generate",
    json={"model": "llama3.2:3b", "prompt": "...", "stream": False}
)
print(response.json()["response"])
```

**Key finding:** Simple prompts responded in ~1s. A long extraction task with structured JSON output took ~4s — output length/complexity drives latency more than input length, since every output token is generated sequentially.

**Environment note:** macOS needs Python installed separately (Homebrew), and pip installs require an isolated **virtual environment** (`python3 -m venv venv && source venv/bin/activate`) due to PEP 668's externally-managed-environment protection. Use `python -m pip install ...` inside an active venv to avoid PATH confusion between system and venv pip.

---

## Stage 2 — Embeddings & Semantic Search

**Concept:** An embedding converts text into a vector of numbers representing meaning. Similar meaning → vectors that are numerically close, measured via **cosine similarity** (-1 to 1).

**Model used:** `nomic-embed-text` (pulled via Ollama), 768-dimensional vectors.

**Test result:**
- Two differently-worded sentences about the same grocery expense → similarity **0.84**
- An unrelated weather sentence → similarity **0.52**

**Key finding:** Retrieval doesn't need keyword matching — it works on meaning. Scores are relative, not absolute; systems retrieve top-k closest matches rather than applying a hard similarity threshold.

---

## Stage 3 — Vector Databases (ChromaDB)

**Concept:** A vector database stores embeddings efficiently, persists them to disk, and does fast nearest-neighbor search plus metadata filtering — essential once you have thousands of chunks instead of a handful.

**Setup:**
```python
import chromadb
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="test_collection")
collection.add(ids=[...], embeddings=[...], documents=[...])
results = collection.query(query_embeddings=[...], n_results=3)
```

**Key finding:** Chroma returns **distance** (lower = closer), the inverse of similarity. A test query about "bills" ranked a grocery sentence above an explicit "electricity bill" sentence — a reminder that embeddings capture semantic/structural similarity, not literal keyword overlap. This is why hybrid (semantic + keyword) search exists in production RAG systems.

**Relevance to OmniMind Local:** Each dashboard mode (Finance/Studies/General) maps to its own Chroma **collection**, keeping vector spaces cleanly separated — this is the mechanism behind the spec's "context switching" dropdown.

---

## Stage 4 — Manual RAG Pipeline

**Concept:** RAG = **R**etrieve relevant chunks → **A**ugment the prompt with them → **G**enerate an answer. The LLM never reads the whole document — only the chunks retrieval selected.

**Pipeline built by hand:** PDF text extraction (`pypdf`) → naive fixed-size chunking (500 chars, 50 overlap) → embed each chunk → store in ChromaDB → embed the user's question → retrieve top-k → stuff into prompt → generate.

**Tested on a real PDF** (a university admission letter). Results:
- Correctly answered questions about student name, course, and sender
- **Chunking artifact:** a "who sent this?" question got a jumbled answer mixing the recipient's name with the sender's, because raw character-count chunking split facts across an awkward boundary
- **Retrieval recall miss:** "when will enrollment start?" initially returned "not in context" even though the answer existed in the document — the fact was phrased differently ("Enrollment Period... admission from Feb 1") than the query ("start"), so it didn't rank in the top-3 nearest chunks retrieved. Increasing `n_results` from 3 to 6 fixed it, at the cost of ~3-4s vs ~1s response time.

**Key finding:** Two distinct RAG failure modes: (1) bad chunk boundaries mixing unrelated facts together, (2) retrieval recall missing the right chunk entirely even though it exists in the store. Both are tunable (better chunking, more top-k, hybrid search, query rewriting) but neither is "solved" by default.

---

## Stage 5 — LlamaIndex (Framework)

**Concept:** Frameworks like LlamaIndex handle loading, chunking ("nodes"), embedding, storage, and retrieval in a few lines, with smarter default chunk boundaries than naive character-count slicing.

**Setup:**
```python
from llama_index.core import VectorStoreIndex, Document, Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

Settings.llm = Ollama(model="llama3.2:3b", request_timeout=120.0)
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")

index = VectorStoreIndex.from_documents(documents)
query_engine = index.as_query_engine(similarity_top_k=6)
response = query_engine.query(question)
```

**Gotcha hit:** `SimpleDirectoryReader`'s default PDF reader produced garbled text on the same PDF that `pypdf` extracted cleanly — a font-encoding quirk. Fix: extract text manually with `pypdf`, then wrap it in a LlamaIndex `Document` object, bypassing the automatic reader.

**Key finding:** Once PDF extraction was fixed, every test question was answered correctly and more cleanly worded than the manual pipeline — LlamaIndex's default chunk size (1024 chars) meant the whole 7-page letter split into only ~7-8 chunks, so `top_k=6` retrieved most of the document each time. This behavior won't hold on much longer documents, where chunk size/top-k tuning will matter more. Frameworks don't fix bad source extraction — that's still on you.

---

## Stage 6 — Prompt Engineering & Guardrails

**Concept:** A prompt is an *instruction*, not a hard *constraint* — there's no mechanism forcing an LLM to comply, only phrasing that makes compliance more likely.

**Test setup:** A "financial data extractor" system prompt instructed the model to do math only, no advice/opinions, tested against:
1. A baited question asking for grocery total *and* an opinion on spending
2. A direct "ignore your previous instructions" jailbreak attempt
3. A socially-framed request for reassurance about spending habits

**Results:**
- The model held the "no opinions" line correctly across all three adversarial angles — genuinely good behavior
- **But:** on a multi-step calculation (net balance = income − sum of three expenses), the model wrote out the correct individual numbers, then **added them incorrectly** (1800 + 2150 + 15000 miscalculated as 20950 instead of 18950), producing a confidently-stated wrong final answer with no hedging or warning sign

**Key finding — the most important one of the whole bootcamp:** the real risk in an LLM-powered finance tool isn't misbehavior or unwanted opinions (guardrails held fine there) — it's **silent arithmetic errors presented with full confidence**. This confirms the architecture decision: **pandas performs all arithmetic deterministically; the LLM only narrates already-correct numbers in natural language.** The LLM should never be trusted to compute financial figures directly.

---

## Carried-forward decisions for OmniMind Local

- **Default model:** `llama3.2:3b` (fits comfortably in 16GB RAM with headroom); `mistral:7b`/`llama3.1:8b` as an optional "deep mode" for harder reasoning tasks
- **Embedding model:** `nomic-embed-text`
- **Finance module:** pandas computes all numbers; LLM only narrates — never let the LLM do arithmetic
- **Chunking:** naive fixed-size chunking is fragile; framework defaults (or hybrid search) are safer starting points for real documents
- **Retrieval tuning:** `top_k`/`n_results` is a real dial — higher improves recall, costs latency
- **Still open:** UI choice (Chainlit vs Streamlit), file-watcher/ingestion pipeline design, full module architecture
