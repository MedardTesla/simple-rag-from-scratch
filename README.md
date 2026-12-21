# Simple RAG from Scratch

A complete Retrieval-Augmented Generation (RAG) pipeline in about 50 lines of Python. It runs entirely on your machine with [Ollama](https://ollama.com), and uses no LangChain, no vector database and no API key.

The goal is to show what a RAG actually does, with every step visible in a single file: [`rag.py`](rag.py).

## How it works

```mermaid
flowchart LR
    subgraph Indexing["Indexing (at startup)"]
        A["docs/*.md"] --> B["Split into paragraphs"]
        B --> C["Embed each chunk"]
        C --> D[("NumPy matrix")]
    end
    subgraph Querying["Querying (for each question)"]
        Q["Question"] --> E["Embed the question"]
        E --> F["Cosine similarity"]
        F --> G["Top 3 chunks"]
        G --> H["Prompt + context"]
        H --> I["Local LLM"]
        I --> J["Answer"]
    end
    D --> F
```

1. **Load and chunk**: every Markdown file in `docs/` is split on blank lines, so one paragraph is one chunk.
2. **Embed**: `nomic-embed-text` turns each chunk into a vector. The vectors are kept in memory as a NumPy array.
3. **Retrieve**: the question is embedded the same way, then compared with every chunk using cosine similarity:

   $$\text{score}(c, q) = \frac{c \cdot q}{\lVert c \rVert \, \lVert q \rVert}$$

4. **Generate**: the 3 best chunks are inserted into a prompt that tells `qwen3:4b-instruct` to answer from that context only, or to say "I don't know".

## Getting started

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/download), running on `localhost:11434`

### Installation

```bash
git clone https://github.com/MedardTesla/simple-rag-from-scratch.git
cd simple-rag-from-scratch
uv sync

# Download the two models (about 2.8 GB in total)
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct
```

### Run it

```bash
uv run rag.py
```

Type `exit` to quit.

## Example

The sample document is a French web page from the mathematics department of the University of Poitiers. The script prints the retrieved chunks before each answer, so you can see what the model was given:

```text
Enter your question (or 'exit' to quit): Quel est le numéro de la hotline pour les inscriptions ?

Retrieved context:
Hotline dédiée exclusivement aux inscriptions:
📞 05 49 36 64 76

📌 Pour toute question relative à un dossier d'inscription (du 1er au 25 juillet 2025 et du 20 au 29 août 2025 ) :

📌 Pour toute autre question liée à la scolarité (notes, inscriptions, documents, etc.) :
📞 05 49 45 45 37

Le numéro de la hotline pour les inscriptions est : 05 49 36 64 76.
```

When the answer isn't in the documents:

```text
Enter your question (or 'exit' to quit): What is the capital of Peru?

I don't know.
```

(Retrieved context omitted in this second example.)

## Use your own documents

Put your `.md` files in `docs/`, separate the ideas with blank lines, and restart the script. Files in subfolders are not read.

## Configuration

Everything is set in `rag.py`:

| Setting | Default | Role |
| --- | --- | --- |
| `OLLAMA` | `http://localhost:11434` | Ollama server URL |
| `EMBED_MODEL` | `nomic-embed-text:latest` | Embedding model |
| `CHAT_MODEL` | `qwen3:4b-instruct` | Model that writes the answer |
| `top_k` in `retrieve()` | `3` | Number of chunks sent to the model |

## Limitations

This is a learning project, and its simplicity has a cost:

- **Naive chunking**: a very short paragraph carries little meaning, and a list broken up by blank lines is scattered over many chunks.
- **No persistence**: all documents are embedded again at each start.
- **Exhaustive search**: each question is compared with every chunk, which suits small collections only.
- **No conversation memory**: each question is handled independently.
- **No error handling**: the script crashes if Ollama is not running or a model is missing.

## Ideas for going further

- [ ] Chunks of a fixed size, with overlap
- [ ] Save embeddings to disk
- [ ] Cite the source file in each answer
- [ ] Hybrid search (BM25 + embeddings) and reranking
- [ ] Stream the answer
- [ ] Measure retrieval quality on a set of test questions
