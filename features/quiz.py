from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from utils.config import GROQ_API_KEY
from features.search import semantic_search
from features.summary import estimate_tokens, get_document_chunks
from prompts.quiz_prompt import QUIZ_GENERATION_PROMPT

QUIZ_TOKEN_THRESHOLD = 4000
MIN_SAMPLE_CHUNKS = 5
MAX_SAMPLE_CHUNKS = 12

class QuizQuestion(BaseModel):
    question: str = Field(description="The MCQ question text")
    options: List[str] = Field(description="List of exactly 4 options", min_length=4, max_length=4)
    correct_answer: str = Field(description="The exact text of the correct option")
    explanation: str = Field(description="Brief explanation of why this answer is correct based on the text")

class Quiz(BaseModel):
    title: str = Field(description="Title of the quiz based on document content")
    questions: List[QuizQuestion] = Field(description="List of generated multiple-choice questions")

def get_llm() -> ChatGroq:
    return ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY, temperature=0.2)

def sample_chunks_evenly(chunks: List[Document], sample_size: int) -> List[Document]:
    """
    Evenly samples chunks across the document to maximize topic coverage.
    """
    total = len(chunks)

    if total <= sample_size:
        return chunks

    step = total / sample_size
    indices = [int(i * step) for i in range(sample_size)]

    return [chunks[i] for i in indices]

def prepare_quiz_context(doc_source: str, topic_query: Optional[str] = None) -> str:
    """
    Selects representative, concept-dense text chunks within the token budget.
    - If a topic_query is provided: Uses semantic_search to retrieve top relevant chunks.
    - If no topic: Uniformly samples chunks across the entire document.
    """
    if topic_query:
        print(f"[Quiz] Fetching topic-specific chunks for: '{topic_query}'")
        search_results = semantic_search(query=topic_query, top_k=6)
        context_text = "\n\n".join([res["content"] for res in search_results])
        return context_text

    # General Document Quiz
    doc_chunks = get_document_chunks(doc_source)
    if not doc_chunks:
        return ""

    full_text = "\n\n".join([c.page_content for c in doc_chunks])
    total_tokens = estimate_tokens(full_text)

    # If within token cap, use all chunks
    if total_tokens <= QUIZ_TOKEN_THRESHOLD:
        return full_text

    # Uniform sampling across document if too large
    sample_size = min(
        max(MIN_SAMPLE_CHUNKS, len(doc_chunks) // 10),
        MAX_SAMPLE_CHUNKS
    )

    sampled_chunks = sample_chunks_evenly(doc_chunks, sample_size)

    # Secondary safeguard: Truncate sampled chunks if individual chunks are unusually large
    final_chunks = []
    current_tokens = 0
    for chunk in sampled_chunks:
        c_tokens = estimate_tokens(chunk.page_content)
        if current_tokens + c_tokens > QUIZ_TOKEN_THRESHOLD and final_chunks:
            break
        final_chunks.append(chunk)
        current_tokens += c_tokens

    print(
        f"[Quiz] Document too large (~{total_tokens} tokens). "
        f"Sampled {len(sampled_chunks)}/{len(doc_chunks)} chunks evenly."
    )

    return "\n\n".join(chunk.page_content for chunk in sampled_chunks)

def generate_quiz(doc_source: str, num_questions: int = 10, topic_query: Optional[str] = None, llm: ChatGroq = None) -> Dict[str, Any]:
    """
    Main orchestrator for Quiz Generation using Pydantic structured output.
    """
    if llm is None:
        llm = get_llm()

    # 1. Retrieve & sample context
    context_text = prepare_quiz_context(doc_source=doc_source, topic_query=topic_query)
    if not context_text:
        return {"error": f"No content found for document: {doc_source}", "quiz": None}

    # 2. Format Prompt
    prompt_text = QUIZ_GENERATION_PROMPT.format(
        num_questions=num_questions,
        document_context=context_text
    )

    # 3. Enforce Structured Output
    structured_llm = llm.with_structured_output(Quiz)

    print(f"[Quiz] Generating {num_questions} questions for '{doc_source}'...")

    try:
        quiz_obj: Quiz = structured_llm.invoke(prompt_text)

        for question in quiz_obj.questions:
            if question.correct_answer not in question.options:
                raise ValueError(f"Correct answer not found in options for question: {question.question}")

        return {
            "error": None,
            "quiz": quiz_obj.model_dump()  # Converts Pydantic object into a clean Python Dict
        }
    except Exception as e:
        print(f"[Quiz Error] Failed to parse quiz output: {e}")
        return {"error": str(e), "quiz": None}

if __name__ == "__main__":
    print("--- Testing Quiz Generator Feature ---")
    test_filename = "19383-Article Text-23396-1-2-20220531.pdf"
    
    # Test 5-question quiz generation
    result = generate_quiz(doc_source=test_filename, num_questions=5)

    if result["error"]:
        print(f"Error: {result['error']}")
    else:
        quiz_data = result["quiz"]
        print(f"\nTitle: {quiz_data['title']}\n" + "=" * 50)
        
        for idx, q in enumerate(quiz_data["questions"], 1):
            print(f"\nQ{idx}: {q['question']}")
            for opt in q["options"]:
                print(f"   - {opt}")
            print(f"✅ Correct Answer: {q['correct_answer']}")
            print(f"Explanation: {q['explanation']}")