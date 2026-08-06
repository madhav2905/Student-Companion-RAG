from typing import Dict, Any, List, Optional
from langchain_groq import ChatGroq
from utils.config import GROQ_API_KEY
from features.search import semantic_search
from memory.chat_memory import ChatMemoryManager
from prompts.chat_prompt import CONDENSE_QUESTION_PROMPT, CHAT_ANSWER_PROMPT

def get_llm() -> ChatGroq:
    """
    Returns a configured Groq LLM instance.
    """
    return ChatGroq(
        model="llama-3.3-70b-versatile", 
        api_key=GROQ_API_KEY, 
        temperature=0
    )

def format_docs_for_context(chunks: List[Dict]) -> str:
    """
    Formats retrieved vector search dictionary items into a clean context string with source citations.
    """
    if not chunks:
        return "No relevant document chunks found."

    formatted_chunks = []
    for chunk in chunks:
        source_info = f"[Source: {chunk.get('source', 'Unknown')}, Page {chunk.get('page', 0)}]"
        content = chunk.get("content", "").strip()
        formatted_chunks.append(f"{source_info}\n{content}")

    return "\n\n---\n\n".join(formatted_chunks)

def condense_user_query(query: str, chat_history: str, llm: ChatGroq) -> str:
    """
    Rewrites a follow-up question into a standalone question using conversation history.
    """
    # If there is no prior chat history, the query is already standalone
    if not chat_history.strip():
        return query

    prompt = CONDENSE_QUESTION_PROMPT.format(
        chat_history=chat_history,
        question=query
    )

    response = llm.invoke(prompt)
    standalone_query = str(response.content).strip()
    return standalone_query

def answer_chat_query(query: str, memory: ChatMemoryManager, doc_source: Optional[str] = None, top_k: int=6, llm: ChatGroq=None) -> Dict[str, Any]:
    """
    Main entry point for conversational Q&A:
    1. Formats chat history.
    2. Rewrites follow-up query into a standalone query.
    3. Retrieves top_k relevant chunks from ChromaDB.
    4. Generates a grounded answer using Groq Llama-3.3-70B.
    5. Updates conversation memory.
    """
    if llm is None:
        llm = get_llm()

    # Get formatted history for prompt injection
    chat_history = memory.get_formatted_history(limit=6)

    # Step 1: Condense query if history exists
    standalone_query = condense_user_query(query, chat_history, llm)

    # Step 2: Semantic search on ChromaDB using standalone query
    retrieved_chunks = semantic_search(query=standalone_query, top_k=top_k, doc_source=doc_source)

    # Step 3: Format context string with explicit citations
    context_str = format_docs_for_context(retrieved_chunks)

    # Step 4: Generate grounded answer via Main System Prompt
    answer_prompt_text = CHAT_ANSWER_PROMPT.format(context=context_str, chat_history=chat_history, question=query)

    response = llm.invoke(answer_prompt_text)
    ai_answer = str(response.content).strip()

    # Step 5: Update conversation history
    memory.add_user_message(query)
    memory.add_ai_message(ai_answer)

    return {
        "answer": ai_answer,
        "standalone_query": standalone_query,
        "retrieved_chunks": retrieved_chunks
    }

if __name__ == "__main__":
    # Initialize shared session memory for testing
    session_memory = ChatMemoryManager()

    # Turn 1: Initial Question
    q1 = "What is the main topic discussed in the paper?"
    print(f"\n[User Q1]: {q1}")
    res1 = answer_chat_query(query=q1, memory=session_memory, top_k=6)
    print(f"[AI Answer]:\n{res1['answer']}\n")

    # Turn 2: Follow-up Question
    q2 = "What does the paper say about e-learning in schools?"
    print(f"\n[User Q2 (Follow-up)]: {q2}")
    res2 = answer_chat_query(query=q2, memory=session_memory, top_k=6)
    print(f"[Standalone Search Query Generated]: {res2['standalone_query']}")
    print(f"[AI Answer]:\n{res2['answer']}\n")