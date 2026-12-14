import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
try:
    from src.chatbot import RAGChatbot
except Exception as e:
    st.error(f"IMPORT ERROR: {type(e).__name__}: {e}")
    st.stop()
load_dotenv()

st.set_page_config(
    page_title="RAG Dataset Chatbot",
    page_icon="📚",
    layout="wide",
)

st.title("📚 RAG-Based Dataset Chatbot")
st.caption("Ask questions and receive answers grounded in the uploaded dataset.")

DEFAULT_DATASET = Path("data/college_faq.csv")

@st.cache_resource(show_spinner="Preparing dataset, embeddings and FAISS index...")
def build_chatbot(dataset_path: str, modified_time: float):
    # modified_time invalidates the cache when the selected file changes.
    return RAGChatbot(dataset_path)

with st.sidebar:
    st.header("Dataset")
    uploaded_file = st.file_uploader("Upload a CSV or JSON file", type=["csv", "json"])
    st.caption("Expected: text-based columns such as question and answer.")
    st.divider()
    st.write("**Retrieval settings**")
    st.write(f"Top-K: {os.getenv('TOP_K', '3')}")
    st.write(f"Similarity threshold: {os.getenv('SIMILARITY_THRESHOLD', '0.35')}")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if uploaded_file is not None:
    upload_dir = Path("data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = upload_dir / uploaded_file.name
    dataset_path.write_bytes(uploaded_file.getvalue())
else:
    dataset_path = DEFAULT_DATASET

if not dataset_path.exists():
    st.error(f"Dataset file not found: {dataset_path}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

try:
    chatbot = build_chatbot(str(dataset_path), dataset_path.stat().st_mtime)
except Exception as exc:
    st.error(f"Could not initialize chatbot: {exc}")
    st.info("Check requirements, dataset format, and internet access for the first embedding-model download.")
    st.stop()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved dataset records"):
                for source in message["sources"]:
                    st.write(f"**{source.metadata.get('source', 'Dataset record')}** · similarity: {source.score:.3f}")
                    st.code(source.text)

question = st.chat_input("Ask something about the dataset...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the dataset and generating an answer..."):
            try:
                result = chatbot.ask(question)
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("Retrieved dataset records"):
                        for source in result["sources"]:
                            st.write(f"**{source.metadata.get('source', 'Dataset record')}** · similarity: {source.score:.3f}")
                            st.code(source.text)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                })
            except Exception as exc:
                error_message = f"An error occurred: {exc}"
                st.error(error_message)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": [],
                })

st.divider()
st.caption("For best results, tune the similarity threshold against your own dataset and evaluation questions.")
