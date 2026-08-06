from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from utils.config import GROQ_API_KEY
from ingestion.vectorstore import get_vector_store
from prompts.summary_prompt import (
    SINGLE_PASS_SUMMARY_PROMPT,
    MAP_SUMMARY_PROMPT,
    REDUCE_SUMMARY_PROMPT
)

# Token threshold for branching
TOKEN_THRESHOLD = 10000
BATCH_TOKEN_SIZE = 4000  # Size of each batch in Map step

def get_llm() -> ChatGroq:
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=GROQ_API_KEY,
        temperature=0
    )

def estimate_tokens(text: str) -> int:
    """
    Estimates the number of tokens in a string using word count approximation (~1 word = 1.33 tokens).
    """
    word_count = len(text.split())
    return int(word_count * 1.33)


def get_document_chunks(doc_source: str) -> List[Document]:
    """
    Retrieves stored chunks from ChromaDB belonging to one specific document, identified by its exact source filename.
    """
    vectorstore = get_vector_store()
    data = vectorstore.get()  # Passing an empty query or fetching all stored records
    
    documents = []
    if not data or "documents" not in data or not data["documents"]:
        return documents

    for i in range(len(data["documents"])):
        doc_text = data["documents"][i]
        metadata = data["metadatas"][i] if "metadatas" in data and data["metadatas"] else {}
        
        # Only keep chunks belonging to the requested document
        if metadata.get("source") == doc_source:
            documents.append(Document(page_content=doc_text, metadata=metadata))
        
    return documents


def single_pass_summary(full_text: str, llm: ChatGroq) -> str:
    """
    Generates a summary in a single LLM pass for documents <= 20k tokens.
    """
    prompt = SINGLE_PASS_SUMMARY_PROMPT.format(document_text=full_text)
    response = llm.invoke(prompt)
    return response.content


def map_reduce_summary(documents: List[Document], llm: ChatGroq) -> str:
    """Generates a summary using Map-Reduce for large documents (> 20k tokens)."""
    # 1. Group documents into batches of ~BATCH_TOKEN_SIZE
    batches: List[str] = []
    current_batch: List[str] = []
    current_batch_tokens = 0

    for doc in documents:
        doc_tokens = estimate_tokens(doc.page_content)
        if current_batch_tokens + doc_tokens > BATCH_TOKEN_SIZE and current_batch:
            batches.append("\n\n".join(current_batch))
            current_batch = [doc.page_content]
            current_batch_tokens = doc_tokens
        else:
            current_batch.append(doc.page_content)
            current_batch_tokens += doc_tokens

    if current_batch:
        batches.append("\n\n".join(current_batch))

    print(f"[Summarizer] Map-Reduce triggered: Document split into {len(batches)} batches.")

    # 2. MAP STEP: Summarize each batch
    map_summaries: List[str] = []
    for idx, batch_text in enumerate(batches):
        print(f"[Summarizer] Processing Map batch {idx + 1}/{len(batches)}...")
        map_prompt = MAP_SUMMARY_PROMPT.format(section_text=batch_text)
        map_res = llm.invoke(map_prompt)
        map_summaries.append(map_res.content)

    # 3. REDUCE STEP: Combine section summaries into final summary
    print("[Summarizer] Processing Reduce step...")
    combined_map_outputs = "\n\n--- Section Summary ---\n\n".join(map_summaries)
    reduce_prompt = REDUCE_SUMMARY_PROMPT.format(combined_summaries=combined_map_outputs)
    reduce_res = llm.invoke(reduce_prompt)

    return reduce_res.content


def generate_document_summary(doc_source: str, llm: ChatGroq = None) -> Dict[str, Any]:
    """
    Main orchestrator function for document summarization.
    Retrieves chunks for one specific document (by filename), checks total tokens, and invokes either Single-Pass or Map-Reduce strategy.
    """
    if llm is None:
        llm = get_llm()

    # Fetch document chunks for the specific document
    chunks = get_document_chunks(doc_source=doc_source)
    if not chunks:
        return {
            "summary": f"No document chunks found for: {doc_source}",
            "strategy_used": "none",
            "total_tokens": 0,
            "chunk_count": 0
        }

    # Combine full text and estimate total tokens
    full_text = "\n\n".join([c.page_content for c in chunks])
    total_tokens = estimate_tokens(full_text)
    
    print(f"[Summarizer] '{doc_source}' — {len(chunks)} chunk(s) | Estimated tokens: ~{total_tokens}")

    # Determine strategy based on token count
    if total_tokens <= TOKEN_THRESHOLD:
        print("[Summarizer] Strategy: Single-Pass Summary")
        summary_text = single_pass_summary(full_text, llm)
        strategy = "single_pass"
    else:
        print("[Summarizer] Strategy: Map-Reduce Summary")
        summary_text = map_reduce_summary(chunks, llm)
        strategy = "map_reduce"

    return {
        "summary": summary_text,
        "strategy_used": strategy,
        "total_tokens": total_tokens,
        "chunk_count": len(chunks),
    }


if __name__ == "__main__":
    print("--- Testing Summarizer Feature ---")

    test_filename = "19383-Article Text-23396-1-2-20220531.pdf"
    result = generate_document_summary(doc_source=test_filename)

    print("\n" + "=" * 50)
    print(f"Strategy Used : {result['strategy_used']}")
    print(f"Total Tokens  : ~{result['total_tokens']}")
    print(f"Chunks Count  : {result['chunk_count']}")
    print("=" * 50 + "\n")

    print("Generated Summary:\n")
    print(result["summary"])