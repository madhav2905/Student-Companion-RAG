# Student Companion AI

An AI-powered academic assistant that lets students upload university documents (handbooks, lecture slides, research papers, syllabi) and ask natural-language questions — with answers grounded **strictly** in the uploaded content. No hallucinations: if the answer isn't in your documents, the app says so.

Built with **Python, LangChain, Groq (Llama 3.3 70B), and ChromaDB**, wrapped in a modern dark-themed **Streamlit** UI.

---

## Features

| Mode | What it does |
|---|---|
| 💬 **Chat (Q&A)** | Ask questions in English; get answers grounded only in your PDFs, with source citations, page numbers, and a confidence score. |
| 📝 **Summary** | Generates comprehensive summary of a document. |
| 🧠 **Quiz** | Generates MCQs with explanations. |
| 🔍 **Search** | Semantic search across all uploaded PDFs, with page numbers and confidence scores. |

---

## Architecture

```text
PDF Upload → Text Extraction → Chunking → Embedding Generation → ChromaDB Vector Store → Retrieval → Prompt Construction → LLM → Answer
```

---

## Tech Stack
 
| Component | Choice | 
|---|---
| Framework | LangChain | 
| PDF Parsing | PyMuPDF (`fitz`) | 
| Vector DB | ChromaDB | 
| Embedding Model | BAAI/bge-m3 (`HuggingFace`) | 
| LLM | Groq — Llama-3.3-70B-Versatile | 
| Frontend | Streamlit | 
| Structured Data & Validation | Pydantic | 

---

## Project Structure

```
Student-Companion/
├── data/
│   ├── chroma_db/
│   └── sample_pdfs/
├── features/
│   ├── chat.py
│   ├── quiz.py
│   ├── search.py
│   └── summary.py
├── ingestion/
│   ├── pdf_loader.py
│   ├── chunker.py
│   └── vectorstore.py
├── memory/
│   └── chat_memory.py
├── prompts/
│   ├── chat_prompt.py
│   ├── quiz_prompt.py
│   └── summary_prompt.py
├── utils/
│   └── config.py
├── app.py
├── test_llm.py
├── .env
└── requirements.txt           
```
