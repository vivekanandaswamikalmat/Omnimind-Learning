import requests

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "llama3.2:3b",
        "prompt": "Explain quantization in one sentence.",
        "stream": False
    }
)
print(response.json()["response"])
