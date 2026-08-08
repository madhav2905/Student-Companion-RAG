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

## Screenshots

<img width="1512" height="909" alt="Screenshot 2026-08-09 at 1 13 03 AM" src="https://github.com/user-attachments/assets/8285a094-5473-4030-995e-c10b7a89ee59" />
<img width="1511" height="908" alt="Screenshot 2026-08-09 at 1 14 12 AM" src="https://github.com/user-attachments/assets/4ef65c96-3903-4f44-9fc6-4bd6e8b1fb11" />
<img width="1512" height="908" alt="Screenshot 2026-08-09 at 1 27 05 AM" src="https://github.com/user-attachments/assets/39309b3b-2513-43a1-a1c2-218879923ebc" />
<img width="1512" height="906" alt="Screenshot 2026-08-09 at 1 27 16 AM" src="https://github.com/user-attachments/assets/24b38c3e-f224-42b5-aad1-36205d21f729" />
<img width="1512" height="907" alt="Screenshot 2026-08-09 at 1 28 47 AM" src="https://github.com/user-attachments/assets/ea9da440-0cd7-4960-929a-4da0ca50a54c" />
<img width="1512" height="909" alt="Screenshot 2026-08-09 at 1 35 51 AM" src="https://github.com/user-attachments/assets/dd8610f9-157d-467d-b883-1b2ffbf90065" />

---

## Contributing
Contributions are welcome! Feel free to open an issue or submit a pull request for new feature ideas or optimizations.

---

## License

This project is open-source and available under the MIT License.
