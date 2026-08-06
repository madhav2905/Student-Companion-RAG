import streamlit as st
from ingestion.pdf_loader import load_pdf
from ingestion.chunker import chunk_documents
from ingestion.vectorstore import add_documents_to_store, get_vector_store
from memory.chat_memory import ChatMemoryManager
from features.chat import answer_chat_query
from features.summary import generate_document_summary
from features.search import semantic_search
from features.quiz import generate_quiz

# Page Config
st.set_page_config(
    page_title="Student Companion - AI Study Assistant",
    page_icon="📚",
    layout="wide"
)

# Session State Initialization
if "chat_memory" not in st.session_state:
    st.session_state.chat_memory = ChatMemoryManager()

if "uploaded_files" not in st.session_state:
    try:
        vectorstore = get_vector_store()
        data = vectorstore.get()
        existing_sources = set()
        if data and "metadatas" in data and data["metadatas"]:
            for meta in data["metadatas"]:
                if meta and "source" in meta:
                    existing_sources.add(meta["source"])
        st.session_state.uploaded_files = list(existing_sources)
    except Exception:
        st.session_state.uploaded_files = []

if "selected_doc" not in st.session_state:
    st.session_state.selected_doc = (
        st.session_state.uploaded_files[0] if st.session_state.uploaded_files else None
    )

if "active_quiz" not in st.session_state:
    st.session_state.active_quiz = None

if "submitted_answers" not in st.session_state:
    st.session_state.submitted_answers = {}

# Sidebar
with st.sidebar:
    st.title("📚 Student Companion")
    st.subheader("Document Manager")

    uploaded_pdf = st.file_uploader("Upload Study Material (PDF)", type=["pdf"])

    if uploaded_pdf is not None:
        file_name = uploaded_pdf.name
        if file_name not in st.session_state.uploaded_files:
            with st.spinner(f"Ingesting '{file_name}' into ChromaDB..."):
                # Load PDF directly from memory bytes
                pdf_bytes = uploaded_pdf.getvalue()
                pages = load_pdf(pdf_bytes, file_name=file_name)
                
                # Chunk and store in vector database
                chunks = chunk_documents(pages)
                add_documents_to_store(chunks)

                st.session_state.uploaded_files.append(file_name)
                st.session_state.selected_doc = file_name
                st.success(f"Ingested '{file_name}' ({len(chunks)} chunks)!")

    if st.session_state.uploaded_files:
        st.write("---")
        selected = st.selectbox(
            "Select Active Document",
            options=st.session_state.uploaded_files,
            index=st.session_state.uploaded_files.index(st.session_state.selected_doc)
            if st.session_state.selected_doc in st.session_state.uploaded_files
            else 0
        )
        if selected != st.session_state.selected_doc:
            st.session_state.selected_doc = selected
            st.session_state.chat_memory.clear()  # Clear memory when switching documents
            st.session_state.active_quiz = None
            st.rerun()
    else:
        st.info("Upload a PDF to get started.")


# Interface Header
st.title("🎓 Smart AI Study Companion")

if not st.session_state.selected_doc:
    st.warning("Please upload or select a document from the sidebar to start.")
    st.stop()

st.caption(f"Active Document: **{st.session_state.selected_doc}**")

tab_chat, tab_summary, tab_quiz, tab_search = st.tabs([
    "💬 Document Chat",
    "📝 Smart Summary",
    "🧠 Practice Quiz",
    "🔍 Semantic Search"
])


# ==========================================
# TAB 1: DOCUMENT CHAT
# ==========================================
with tab_chat:
    st.subheader("Conversational Q&A")

    col_clear, col_space = st.columns([1, 5])
    with col_clear:
        if st.button("Clear Chat Memory"):
            st.session_state.chat_memory.clear()
            st.rerun()

    # Render Chat Messages from ChatMemoryManager
    messages = st.session_state.chat_memory.get_messages()
    for msg in messages:
        role = "user" if msg.type == "human" else "assistant"
        with st.chat_message(role):
            st.markdown(msg.content)

    # Chat Input
    user_query = st.chat_input("Ask a question about this document...")
    if user_query:
        # Display User Input
        with st.chat_message("user"):
            st.markdown(user_query)

        # Generate Response using features.chat
        with st.chat_message("assistant"):
            with st.spinner("Searching document & generating response..."):
                result = answer_chat_query(
                    query=user_query,
                    memory=st.session_state.chat_memory,
                    doc_source=st.session_state.selected_doc
                )
                st.markdown(result["answer"])

                # Expandable Source Citations
                if result["retrieved_chunks"]:
                    with st.expander("📚 View Retrieved Sources"):
                        for idx, chunk in enumerate(result["retrieved_chunks"], 1):
                            st.markdown(
                                f"**[{idx}] Source:** `{chunk['source']}` (Page {chunk['page']}) | "
                                f"**Relevance:** {chunk['confidence_score']}"
                            )
                            st.caption(chunk["content"][:200] + "...")


# ==========================================
# TAB 2: SUMMARY
# ==========================================
with tab_summary:
    st.subheader("Document Executive Summary")

    if st.button("Generate Summary", type="primary"):
        with st.spinner("Processing document summary..."):
            summary_result = generate_document_summary(doc_source=st.session_state.selected_doc)
            
            st.info(
                f"**Strategy Used:** `{summary_result['strategy_used']}` | "
                f"**Estimated Tokens:** `~{summary_result['total_tokens']}` | "
                f"**Chunks Processed:** `{summary_result['chunk_count']}`"
            )
            st.markdown(summary_result["summary"])


# ==========================================
# TAB 3: QUIZ
# ==========================================
with tab_quiz:
    st.subheader("Interactive Practice Quiz")

    c1, c2 = st.columns([3, 1])
    with c1:
        topic_input = st.text_input("Quiz Topic (Optional, leave blank for general quiz):", value="")
    with c2:
        num_q = st.number_input("Questions:", min_value=3, max_value=10, value=5)

    if st.button("Generate Quiz", type="primary"):
        with st.spinner("Formulating multiple-choice questions..."):
            quiz_resp = generate_quiz(
                doc_source=st.session_state.selected_doc,
                num_questions=num_q,
                topic_query=topic_input.strip() if topic_input.strip() else None
            )

            if quiz_resp["error"]:
                st.error(f"Failed to generate quiz: {quiz_resp['error']}")
            else:
                st.session_state.active_quiz = quiz_resp["quiz"]
                st.session_state.submitted_answers = {}

    # Render Active Quiz UI
    if st.session_state.active_quiz:
        quiz = st.session_state.active_quiz
        st.write("---")
        st.markdown(f"### 📋 {quiz['title']}")

        for idx, q in enumerate(quiz["questions"]):
            st.markdown(f"**Q{idx + 1}: {q['question']}**")

            # Selection Box for Options
            user_choice = st.radio(
                "Select an option:",
                options=q["options"],
                index=None,
                key=f"q_radio_{idx}"
            )

            # Check Answer Button
            if st.button(f"Submit Answer Q{idx + 1}", key=f"q_btn_{idx}"):
                st.session_state.submitted_answers[idx] = user_choice

            # Display Answer Feedback if Submitted
            if idx in st.session_state.submitted_answers:
                selected = st.session_state.submitted_answers[idx]
                if selected == q["correct_answer"]:
                    st.success("✅ Correct Answer!")
                else:
                    st.error(f"❌ Incorrect. Correct Option: **{q['correct_answer']}**")
                st.info(f"💡 **Explanation:** {q['explanation']}")

            st.write("---")


# ==========================================
# TAB 4: SEMANTIC SEARCH
# ==========================================
with tab_search:
    st.subheader("Vector Store Search")

    search_query = st.text_input("Enter search phrase or concept:", value="")
    top_k_val = st.slider("Results Count:", min_value=1, max_value=10, value=4)

    if search_query:
        with st.spinner("Searching vector store..."):
            results = semantic_search(query=search_query, top_k=top_k_val, doc_source=st.session_state.selected_doc)

            st.write(f"Found **{len(results)}** matching excerpts:")
            for i, res in enumerate(results, 1):
                with st.expander(
                    f"Result #{i} | Relevance: {res['confidence_score']} | Source: {res['source']} (Page {res['page']})"
                ):
                    st.markdown(f"**Content Excerpt:**\n\n{res['content']}")
                    st.caption(f"Chunk ID: `{res['chunk_id']}` | Distance Score: `{res['raw_distance']}`")