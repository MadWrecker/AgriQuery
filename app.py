
"""
AgriQuery - Agricultural RAG Chatbot
Streamlit + E5 + FAISS + Qwen2.5
"""

import streamlit as st

from retrieve import search
from generate import AgriQueryGenerator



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

st.error("DEBUG TEST: UPDATED APP.PY IS RUNNING")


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
                            f"**Source {i}: {item['title']}**"
                        )

                        st.caption(
                            f"Similarity: {item['similarity']:.3f}"
                        )

                        st.markdown(
                            f"[Open source document]({item['source_url']})"
                        )

                        st.write(item["text"])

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

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Retrieving relevant agricultural information..."
            ):

                retrieved_documents = search(
                    question,
                    top_k=top_k
                )

            if not retrieved_documents:

                answer = (
                    "No relevant agricultural information "
                    "was found in the knowledge base."
                )

                sources = []

            else:

                with st.spinner(
                    "Generating your agricultural answer..."
                ):

                    generator = load_generator()

                    answer = generator.generate_answer(
                        question,
                        retrieved_documents,
                        language=language
                    )

                    st.write("DEBUG - Generated answer:", repr(answer))
                    st.write("DEBUG - Answer length:", len(answer))
                    st.write("DEBUG - Retrieved documents:", len(retrieved_documents))

                sources = retrieved_documents

            st.markdown("### 🌿 AgriQuery Answer")

            st.markdown(answer)

            if sources:

                with st.expander("📚 View retrieved sources"):

                    for i, item in enumerate(sources, 1):

                        st.markdown(
                            f"**Source {i}: {item['title']}**"
                        )

                        st.caption(
                            f"Similarity: {item['similarity']:.3f}"
                        )

                        st.markdown(
                            f"[Open source document]({item['source_url']})"
                        )

                        st.write(item["text"])

                        st.divider()

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

        except Exception as exc:

            error_message = f"An error occurred: {exc}"

            st.error(error_message)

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
