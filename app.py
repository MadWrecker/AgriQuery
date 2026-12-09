
"""
AgriQuery - Agricultural RAG Chatbot
Streamlit + E5 + FAISS + Qwen2.5
"""

import streamlit as st

from retrieve import search
from generate import AgriQueryGenerator


# --------------------------------------------------
# BASIC CHAT
# --------------------------------------------------

def handle_basic_chat(question):
    """Handle greetings and basic conversational messages."""

    message = question.lower().strip()
    message = message.rstrip("!.,? ")

    greetings = {
        "hi": "Hello! 🌱 Welcome to AgriQuery. How can I help you with agriculture today?",
        "hello": "Hello! 🌱 I'm AgriQuery, your agricultural information assistant. What would you like to know?",
        "hey": "Hey! 🌱 Feel free to ask me an agricultural question.",
        "good morning": "Good morning! 🌞 How can I help you with agriculture today?",
        "good afternoon": "Good afternoon! 🌱 What agricultural question can I help you with?",
        "good evening": "Good evening! 🌱 How can I assist you today?",
        "how are you": "I'm doing well, thank you! 🌱 Ready to help with your agricultural questions.",
        "thanks": "You're welcome! 🌱 Happy to help.",
        "thank you": "You're welcome! 🌱 Let me know if you have another agricultural question.",
        "bye": "Goodbye! 🌱 Happy farming!"
    }

    return greetings.get(message)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AgriQuery",
    page_icon="🌱",
    layout="centered"
)


# --------------------------------------------------
# MODEL CACHING
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading Qwen generation model...")
def load_generator():
    return AgriQueryGenerator()


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🌱 AgriQuery")

st.caption(
    "Agricultural Question Answering using "
    "Transformer-Based Semantic Retrieval and RAG"
)

st.write(
    "Ask questions about agriculture and receive "
    "answers generated from retrieved agricultural documents."
)


# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

with st.sidebar:

    st.header("⚙️ Settings")

    language = st.selectbox(
        "Response language",
        ["English", "Malayalam"]
    )

    top_k = st.slider(
        "Retrieved passages",
        min_value=1,
        max_value=5,
        value=3
    )

    st.divider()

    st.markdown("### About AgriQuery")

    st.write(
        "AgriQuery uses pretrained Transformer models "
        "and a FAISS vector database to retrieve "
        "and generate agricultural information."
    )

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()


# --------------------------------------------------
# DISPLAY PREVIOUS MESSAGES
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("📚 View sources"):

                    for i, item in enumerate(sources, 1):

                        st.markdown(
                            f"**Source {i}: {item.get('title', 'Unknown document')}**"
                        )

                        st.caption(
                            f"Similarity: {item.get('similarity', 0):.3f}"
                        )

                        source_url = item.get("source_url", "")

                        if source_url:
                            st.markdown(
                                f"[Open source document]({source_url})"
                            )

                        st.write(item.get("text", ""))

                        st.divider()


# --------------------------------------------------
# CHAT INPUT
# --------------------------------------------------

question = st.chat_input(
    "Ask an agricultural question..."
)


# --------------------------------------------------
# RAG PIPELINE
# --------------------------------------------------

if question:

    basic_response = handle_basic_chat(question)

    # Handle greetings without loading ML models.
    if basic_response:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        st.session_state.messages.append({
            "role": "assistant",
            "content": basic_response,
            "sources": []
        })

        st.rerun()

    else:

        # Display user question.
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            answer = None
            sources = []

            try:

                # ----------------------------------
                # STEP 1: RETRIEVAL
                # ----------------------------------

                with st.status(
                    "Processing your agricultural question...",
                    expanded=True
                ) as status:

                    st.write("🔍 Step 1: Loading E5 and searching FAISS...")

                    retrieved_documents = search(
                        question,
                        top_k=top_k
                    )

                    document_count = len(retrieved_documents)

                    st.write(
                        f"Retrieved documents: {document_count}"
                    )

                    if not retrieved_documents:

                        status.update(
                            label="No relevant documents found.",
                            state="complete"
                        )

                        answer = (
                            "No relevant agricultural information "
                            "was found in the knowledge base."
                        )

                    else:

                        st.write("✅ Step 1 completed: Retrieval successful.")

                        # ----------------------------------
                        # STEP 2: LOAD QWEN
                        # ----------------------------------

                        st.write(
                            "🧠 Step 2: Loading Qwen2.5 generation model..."
                        )

                        generator = load_generator()

                        st.write("✅ Step 2 completed: Qwen loaded.")

                        # ----------------------------------
                        # STEP 3: GENERATE ANSWER
                        # ----------------------------------

                        st.write(
                            "✍️ Step 3: Generating agricultural answer..."
                        )

                        answer = generator.generate_answer(
                            question,
                            retrieved_documents,
                            language=language
                        )

                        st.write("Generation completed.")

                        st.write(
                            "Generated answer:",
                            repr(answer)
                        )

                        if answer is not None:
                            st.write(
                                "Answer length:",
                                len(answer)
                            )

                        status.update(
                            label="Processing completed.",
                            state="complete"
                        )

                        sources = retrieved_documents

                # ----------------------------------
                # STEP 4: VALIDATE ANSWER
                # ----------------------------------

                if answer is None or not str(answer).strip():

                    answer = (
                        "⚠️ AgriQuery retrieved information, "
                        "but the generation model returned an empty answer. "
                        "Please check the application logs."
                    )

                    st.warning(answer)

                else:

                    st.markdown("### 🌿 AgriQuery Answer")
                    st.markdown(str(answer))

                # ----------------------------------
                # DISPLAY SOURCES
                # ----------------------------------

                if sources:

                    with st.expander("📚 View retrieved sources"):

                        for i, item in enumerate(sources, 1):

                            st.markdown(
                                f"**Source {i}: {item.get('title', 'Unknown document')}**"
                            )

                            st.caption(
                                f"Similarity: {item.get('similarity', 0):.3f}"
                            )

                            source_url = item.get("source_url", "")

                            if source_url:
                                st.markdown(
                                    f"[Open source document]({source_url})"
                                )

                            st.write(item.get("text", ""))

                            st.divider()

                # Save assistant response.
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": str(answer),
                    "sources": sources
                })

            except Exception as exc:

                error_message = (
                    f"AgriQuery encountered an error: {exc}"
                )

                st.error(error_message)

                # Show full traceback in the app.
                st.exception(exc)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AgriQuery | E5 Embeddings • FAISS Retrieval • "
    "Qwen2.5 Generation"
)
