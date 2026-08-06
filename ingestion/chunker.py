from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List
import os
from ingestion.pdf_loader import load_pdf

def chunk_documents(documents: List[Document], chunk_size: int=1000, chunk_overlap: int=100) -> List[Document]:
    """
    Splits page-level Documents into smaller chunks while preserving page & source metadata.

    Returns:
        List[Document]: Smaller chunked Document objects with inherited metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunked_documents = splitter.split_documents(documents)

    # Attach a unique chunk_id to every chunk
    for idx, doc in enumerate(chunked_documents):
        doc.metadata["chunk_id"] = f"{doc.metadata.get('source', 'doc')}_p{doc.metadata.get('page', 0)}_c{idx}"
    
    return chunked_documents

if __name__ == "__main__":
    test_path = "data/sample_pdfs/19383-Article Text-23396-1-2-20220531.pdf"

    if os.path.exists(test_path):
        pages = load_pdf(test_path)
        chunks = chunk_documents(pages)
        print(f"Total pages: {len(pages)}")
        print(f"Total chunks: {len(chunks)}")
        print("--- First chunk ---")
        print(chunks[0].page_content)
        print("Metadata:", chunks[0].metadata)
        print("--- Second chunk ---")
        print(chunks[1].page_content)
        print("Metadata:", chunks[1].metadata)