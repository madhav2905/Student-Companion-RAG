# 🎓 Student Companion AI

An AI-powered assistant that lets students upload university documents (handbooks, lecture slides, notices, syllabi, research papers) and ask natural-language questions — with answers grounded **strictly** in the uploaded content. No hallucinations: if the answer isn't in your documents, the app says so.

Built with **Python, LangChain-style RAG architecture, Groq, and FAISS**, wrapped in a modern dark-themed **Streamlit** UI.

---

## ✨ Features

| Mode | What it does |
|---|---|
| 💬 **Chat (Q&A)** | Ask questions in plain English; get answers grounded only in your PDFs, with source citations, page numbers, and a confidence score |
| 📝 **Summary Mode** | Generates Short / Detailed / Bullet summaries of a document |
| 🧩 **Quiz Mode** | Generates multiple-choice quizzes (configurable count & difficulty) with explanations |
| 🔍 **Search Mode** | Semantic search across all uploaded PDFs, with page numbers and confidence scores |
