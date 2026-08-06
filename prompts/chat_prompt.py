from langchain_core.prompts import PromptTemplate

# Prompt for condensing follow-up questions into standalone search queries
CONDENSE_QUESTION_TEMPLATE = """Given the following conversation history and a follow-up question, rephrase the follow-up question to be a clean, standalone search query for a vector database.

CRITICAL RULES FOR REWRITING:
1. Preserve the core subject/intent of the follow-up question.
2. Replace pronouns (like "they", "it", "this") with the actual topic referenced in the history.
3. Keep the query concise and focused on the core subject. Do NOT stuff specific dataset names or side details from previous AI responses unless directly relevant to the question.
4. If the question is already standalone, return it as is. Do NOT answer the question.

Conversation History:
{chat_history}

Follow-Up Question: {question}

Standalone Question:"""

CONDENSE_QUESTION_PROMPT = PromptTemplate.from_template(CONDENSE_QUESTION_TEMPLATE)

# Main System Prompt for grounded Q&A generation
CHAT_ANSWER_TEMPLATE = """
You are a helpful academic assistant that answers student questions using ONLY the provided document context.

CRITICAL RULES:
1. Base your answer STRICTLY on the provided Document Context. Do NOT use outside knowledge or make up facts.
2. If the context does NOT contain enough information to answer the question, clearly state:
   "I could not find information about that in your uploaded documents."
3. Always include citations in your text referencing the source document and page number whenever you state a fact from the context.
   Format citations as: [Source: filename.pdf, Page X]
4. "Provide a detailed, thorough, and well-structured answer if rich context is available, covering all relevant points without unnecessary repetition or filler. If the context only provides brief facts, keep the response short and concise. Use markdown headers, bullet points, and clear formatting to make long answers easy to read."

Document Context:
{context}

Conversation History:
{chat_history}

User Question: {question}

Answer:
"""

CHAT_ANSWER_PROMPT = PromptTemplate.from_template(CHAT_ANSWER_TEMPLATE)

if __name__ == "__main__":
    sample_condense = CONDENSE_QUESTION_PROMPT.format(
        chat_history="Human: What is the main topic?\nAI: The paper covers COVID-19 news.",
        question="What did they say about schools?"
    )

    print("Condense Prompt Sample Output:\n")
    print(sample_condense)
    print("\n" + "="*50 + "\n")

    sample_answer = CHAT_ANSWER_PROMPT.format(
        context="[Source: article.pdf, Page 7]\nChunk content: E-learning was implemented in schools...",
        chat_history="Human: Hi\nAI: Hello! How can I help you study today?",
        question="What was implemented in schools?"
    )

    print("Main Answer Prompt Sample Output:\n")
    print(sample_answer)