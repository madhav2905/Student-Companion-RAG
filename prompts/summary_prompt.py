from langchain_core.prompts import PromptTemplate

# 1. SINGLE-PASS SUMMARY PROMPT (<= 20k tokens)
SINGLE_PASS_SUMMARY_TEMPLATE = """
You are an expert academic assistant summarizing a document for a student. Your task is to generate a detailed comprehensive summary of the provided document.

CRITICAL RULES:
1. Base your summary STRICTLY on the provided Document Text. Do NOT use outside knowledge or invent details.
2. Use clear markdown headings and bullet points where appropriate.
3. Keep the language academic, clear, and direct. Avoid introduction or any conversational filler.

Document Text:
{document_text}

Summary:
"""

SINGLE_PASS_SUMMARY_PROMPT = PromptTemplate.from_template(SINGLE_PASS_SUMMARY_TEMPLATE)

# 2. MAP STEP PROMPT (For batch processing > 20k tokens)
MAP_SUMMARY_TEMPLATE = """
You are an expert academic assistant. Summarize ONLY the following section of a larger document.

CRITICAL RULES:
1. Include ONLY facts explicitly stated in this section text. Do not add outside knowledge.
2. Focus on the important concepts discussed in this section.
3. Capture all key facts and points from this section, do not omit details for the sake of brevity. Use bullet points for clarity.

Section Text:
{section_text}

Section Summary:
"""

MAP_SUMMARY_PROMPT = PromptTemplate.from_template(MAP_SUMMARY_TEMPLATE)

# 3. REDUCE STEP PROMPT (Synthesizing Map outputs)
REDUCE_SUMMARY_TEMPLATE = """
You are an expert academic assistant. The following are summaries of different sections from the same document.
Consolidate all provided section summaries, eliminate duplicates, resolve cross-section context, and build a single cohesive summary.

CRITICAL RULES:
1. Base your summary STRICTLY on the provided section summaries. Do NOT use outside knowledge.
2. Preserve all important information and topics from every section.
3. If different sections discuss different concepts, include all of them.
4. Do NOT let introductory sections dominate the summary.
5. Maintain the logical flow of the original document.
6. Do NOT include citations, section numbers or page numbers. Present it as a unified document summary.

Section Summaries:
{combined_summaries}

Final Summary:
"""

REDUCE_SUMMARY_PROMPT = PromptTemplate.from_template(REDUCE_SUMMARY_TEMPLATE)

if __name__ == "__main__":
    print("--- Testing SINGLE_PASS_SUMMARY_PROMPT ---")
    single_pass_input = SINGLE_PASS_SUMMARY_PROMPT.format(
        document_text="This is a test document about RAG pipelines."
    )
    print(single_pass_input)

    print("\n--- Testing MAP_SUMMARY_PROMPT ---")
    map_input = MAP_SUMMARY_PROMPT.format(
        section_text="This section covers vector databases like ChromaDB."
    )
    print(map_input)

    print("\n--- Testing REDUCE_SUMMARY_PROMPT ---")
    reduce_input = REDUCE_SUMMARY_PROMPT.format(
        combined_summaries="- Section 1: Intro to RAG.\n- Section 2: ChromaDB usage."
    )
    print(reduce_input)