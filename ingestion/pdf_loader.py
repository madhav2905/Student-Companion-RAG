import fitz
from langchain_core.documents import Document
from typing import List, Union
import os

def load_pdf(file_input: Union[str, bytes], file_name: str = "document.pdf") -> List[Document]:
    """
    Extracts text page-by-page from a PDF using PyMuPDF and wraps each page in a LangChain Document.
    
    Returns:
        List[Document]: List of LangChain Document objects with page content and metadata.
    """
    documents = []
    
    # Open PDF depending on whether input is a file path or raw bytes
    if isinstance(file_input, str):
        doc = fitz.open(file_input)
        file_name = os.path.basename(file_input)
    elif isinstance(file_input, bytes):
        doc = fitz.open(stream=file_input, filetype="pdf")
    else:
        raise ValueError("file_input must be either a file path string or bytes.")

    try:
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text").strip()
            
            # Skip empty pages (without text)
            if not text:
                continue
                
            metadata = {
                "source": file_name,
                "page": page_num + 1
            }
            
            documents.append(Document(page_content=text, metadata=metadata))
            
    finally:
        doc.close()
        
    return documents

if __name__ == "__main__":
    test_path = "data/sample_pdfs/19383-Article Text-23396-1-2-20220531.pdf"
    if os.path.exists(test_path):
        result = load_pdf(test_path)
        print(f"Total pages extracted: {len(result)}")
        print("--- First page preview ---")
        print(result[0].page_content[:300])
        print("Metadata:", result[0].metadata)