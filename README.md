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

---

## Setup
 
**1. Clone and create a virtual environment**
```bash
git clone <repo-url>
cd student-companion-rag
python3 -m venv venv
source venv/bin/activate
```
 
**2. Install dependencies**
```bash
pip install -r requirements.txt
```
> Note: `sentence-transformers` pulls in PyTorch as a dependency — expect a sizeable first-time download (a few GB).
 
**3. Add your Groq API key**
 
Create a `.env` file in the project root:
```
GROQ_API_KEY=your_key_here
```
Get a free key at [console.groq.com](https://console.groq.com).
 
**4. Run the app**
```bash
python -m streamlit run app.py
```
> Use `python -m streamlit run` rather than a bare `streamlit run` if you have multiple Python environments (e.g. Anaconda) installed — this avoids `PATH` conflicts pulling in the wrong interpreter.
 
---
