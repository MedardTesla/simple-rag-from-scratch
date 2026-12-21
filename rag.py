import numpy as np
import requests
from pathlib import Path

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text:latest"
CHAT_MODEL = "qwen3:4b-instruct"

def embed(texts):
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": texts})
    return np.array(r.json()["embeddings"])   

def ask_llm(prompt):
    r = requests.post(f"{OLLAMA}/api/chat", json={"model": CHAT_MODEL, "stream": False, "messages": [{"role": "user", "content": prompt}]})
    return r.json()["message"]["content"]


chunks = []

for file in Path("docs").glob("*.md"):
    chunks += [p.strip() for p in file.read_text(encoding="utf-8").split("\n\n") if p.strip()]



chunk_vectors = embed(chunks)



def retrieve(query, top_k=3):
    q = embed([query])[0]
    scores = chunk_vectors @ q / (np.linalg.norm(chunk_vectors, axis=1) * np.linalg.norm(q))
    return [chunks[i] for i in np.argsort(scores)[::-1][:top_k]]


while True:
    query = input("Enter your question (or 'exit' to quit): ")
    if query.lower() == "exit":
        break

    context = "\n\n".join(retrieve(query))
    print(f"\nRetrieved context:\n{context}\n")
    prompt = f""" Answer the question using ONLY the context below.
If the answer isn't in the context, say "I don't know".
    
context:
{context}
    
Question: {query}"""
    print("\n" + ask_llm(prompt) + "\n")