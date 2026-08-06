import os
from typing import List
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from ingestion.pdf_loader import load_pdf
from ingestion.chunker import chunk_documents

def get_embedding_model() -> HuggingFaceEmbeddings:

    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs={"device": "mps"},
        encode_kwargs={"normalize_embeddings": True}
    )

def get_vector_store() -> Chroma:
    embeddings = get_embedding_model()

    vectorstore = Chroma(
        collection_name="student_companion_docs",
        embedding_function=embeddings,
        persist_directory="data/chroma_db"
    )
    return vectorstore

def add_documents_to_store(chunks: List[Document]) -> None:
    """
    Adds a list of chunked Document objects to the Chroma vector store.
    """
    vectorstore = get_vector_store()

    # Extract unique IDs from metadata generated in chunker.py
    ids = [chunk.metadata.get("chunk_id") for chunk in chunks]

    # Add documents to ChromaDB
    vectorstore.add_documents(documents=chunks, ids=ids)
    print(f"Successfully added {len(chunks)} chunks to ChromaDB.")

if __name__ == "__main__":
    test_path = "data/sample_pdfs/19383-Article Text-23396-1-2-20220531.pdf"

    if os.path.exists(test_path):
        pages = load_pdf(test_path)
        chunks = chunk_documents(pages)
        add_documents_to_store(chunks)
        print(f"Added {len(chunks)} chunks to ChromaDB.")

        # Testing retrieval
        print("Testing Retrieval...")
        db = get_vector_store()
        query = "What is the main topic of the paper?"
        results = db.similarity_search_with_score(query, k=2)

        for idx, (doc, score) in enumerate(results, start=1):
            print(f"\n--- Result {idx} (Distance Score: {score:.4f}) ---")
            print("Source:", doc.metadata.get("source"))
            print("Page:", doc.metadata.get("page"))
            print("Chunk ID:", doc.metadata.get("chunk_id"))
            print("Content Preview:", doc.page_content[:200])