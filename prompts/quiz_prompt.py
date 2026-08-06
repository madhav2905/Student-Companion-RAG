from langchain_core.prompts import PromptTemplate

QUIZ_GENERATION_TEMPLATE = """
You are an expert academic assistant creating a multiple-choice quiz for a student, based STRICTLY on the provided document content.

CRITICAL RULES:
1. Generate EXACTLY {num_questions} clear, unambiguous multiple-choice questions (MCQs).
2. Each question must have EXACTLY 4 answer options.
3. Base every question, correct answer, and explanation STRICTLY on the provided Document Context. Do NOT use outside knowledge or make assumptions.
4. Each question must have exactly ONE clearly correct answer among the 4 options.
5. Distribute the questions across different concepts discussed in the document.
6. Avoid asking multiple questions about the same fact or closely related topic.
7. Cover as much of the provided document context as possible by generating questions from different sections and concepts while maintaining question quality.
8. Provide a brief explanation for why the correct answer is correct, referencing the content.
9. Return ONLY valid JSON. Do NOT include any conversational text, preamble, postamble, or markdown code fences (no ```json). Your entire response must be a single valid JSON array and nothing else.

Required JSON format (follow this exact structure):
[
  {{
    "question": "What is the primary purpose of the FaCov dataset?",
    "options": [
      "To detect spam emails",
      "To compile and fact-check COVID-19 related articles and claims",
      "To translate COVID-19 news into multiple languages",
      "To track vaccine distribution logistics"
    ],
    "correct_answer": "To compile and fact-check COVID-19 related articles and claims",
    "explanation": "The document states that FaCov is a collection of full-length articles that discuss and determine the truth value of widespread COVID-19 news and claims."
  }}
]

Document Context:
{document_context}

Generate a quiz containing {num_questions} high-quality questions in the exact JSON format shown above.
"""

QUIZ_GENERATION_PROMPT = PromptTemplate.from_template(QUIZ_GENERATION_TEMPLATE)

if __name__ == "__main__":
    test_prompt = QUIZ_GENERATION_PROMPT.format(
        num_questions=3,
        document_context="FaCov is a dataset of COVID-19 fact-check articles collected from 13 fact-checking websites, spanning 2019-2021."
    )
    print(test_prompt)