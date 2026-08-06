from typing import List, Dict, Optional
from ingestion.vectorstore import get_vector_store

def semantic_search(query: str, top_k: int = 4, doc_source: Optional[str] = None) -> List[Dict]:
    """
    Performs semantic search on the Chroma vector store.
        
    Returns:
        List[Dict]: List of dictionary results with content, metadata, and distance scores.
    """
    vectorstore = get_vector_store()

    # ChromaDB metadata filter
    filter_dict = {"source": doc_source} if doc_source else None

    results = vectorstore.similarity_search_with_score(
        query=query, 
        k=top_k,
        filter=filter_dict
    )

    # Format raw (Document, score) tuples into clean Python dictionaries
    formatted_results = []
    for doc, score in results:
        distance = float(score)
        
        # Convert L2 distance to a relevance percentage
        confidence = round((1 - (distance / 2)) * 100, 2)

        formatted_results.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", 0),
            "chunk_id": doc.metadata.get("chunk_id", ""),
            "raw_distance": round(distance, 4),
            "confidence_score": f"{confidence}%"
        })
        
    return formatted_results

if __name__ == "__main__":
    test_query = "e-learning in schools"

    # Test: Global search across all docs
    search_output = semantic_search(query=test_query, top_k=2)

    print(f"\nFound {len(search_output)} results for query: '{test_query}'")
    for idx, item in enumerate(search_output, start=1):
        print(f"\n[{idx}] Source: {item['source']} (Page {item['page']}) | Confidence: {item['confidence_score']} (Distance: {item['raw_distance']})")
        print(f"Chunk ID: {item['chunk_id']}")
        print(f"Content Preview: {item['content'][:150]}...")