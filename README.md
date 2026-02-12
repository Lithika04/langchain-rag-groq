# LangChain RAG with Groq

A simple Retrieval-Augmented Generation (RAG) project built using LangChain.

## 🔹 Project Overview

This project answers questions based on a local text file (`data.txt`) using:

- Semantic search (FAISS)
- HuggingFace embeddings
- Groq LLM (LLaMA 3.1)
- LangChain LCEL pipeline

The system retrieves relevant document chunks and generates grounded responses.

---

## 🛠 Tech Stack

- Python
- LangChain v1
- FAISS (Vector Database)
- HuggingFace Embeddings (all-MiniLM-L6-v2)
- Groq LLM
- python-dotenv

---

## ▶️ How to Run

1. Create virtual environment
2. Install dependencies
3. Add `GROQ_API_KEY` inside `.env`
4. Run:

```bash
python main.py
