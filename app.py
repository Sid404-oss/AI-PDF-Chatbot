
import streamlit as st
import hashlib

from pdf_reader import extract_text_from_pdf
from chunking import create_chunks
from embeddings import create_embeddings, create_query_embedding
from vector_store import create_faiss_index, search_similar_chunks
from chatbot import generate_answer


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="NeuraPDF",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background: #0b0d17;
    color: #f1f1f7;
}

[data-testid="stSidebar"] {
    background: #111421;
    border-right: 1px solid #252a3b;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1150px;
}

h1, h2, h3, p, label {
    color: #f1f1f7;
}

.hero {
    background: linear-gradient(120deg, #171b31, #24204a);
    border: 1px solid #39345f;
    padding: 30px;
    border-radius: 20px;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 34px;
    font-weight: 750;
    color: white;
    margin-bottom: 8px;
}

.hero-subtitle {
    color: #b5b5ce;
    font-size: 15px;
}

.brand {
    font-size: 25px;
    font-weight: 800;
    color: #a78bfa;
    padding: 15px 0 5px 0;
}

.sidebar-text {
    color: #a6a9bd;
    font-size: 13px;
}

.stat-card {
    background: #151a2a;
    border: 1px solid #292f45;
    padding: 18px;
    border-radius: 15px;
    text-align: center;
}

.stat-number {
    color: #a78bfa;
    font-size: 27px;
    font-weight: 750;
}

.stat-label {
    color: #a6a9bd;
    font-size: 13px;
}

.section-title {
    font-size: 20px;
    font-weight: 700;
    margin: 25px 0 15px 0;
}

div[data-testid="stChatMessage"] {
    background: #151a2a;
    border: 1px solid #292f45;
    border-radius: 15px;
    padding: 15px;
    margin-bottom: 12px;
}

.stButton > button {
    background: linear-gradient(90deg, #7c3aed, #6366f1);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 10px 18px;
    transition: 0.2s;
}

.stButton > button:hover {
    border: 1px solid #a78bfa;
    background: #6d28d9;
    color: white;
}

.stTextInput input {
    background: #151a2a;
    color: white;
    border: 1px solid #343a52;
    border-radius: 10px;
}

div[data-testid="stFileUploader"] {
    background: #151a2a;
    border: 1px dashed #555078;
    border-radius: 12px;
    padding: 12px;
}

hr {
    border-color: #292f45;
}


#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

/* Clean single chat input bar */
div[data-testid="stChatInput"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
}

div[data-testid="stChatInput"] > div {
    background: #171b2b !important;
    border: 1px solid #343a52 !important;
    border-radius: 14px !important;
    box-shadow: none !important;
}

div[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: white !important;
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
}

div[data-testid="stChatInput"] textarea:focus {
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
}

div[data-testid="stChatInput"] button {
    background: #7c3aed !important;
    color: white !important;
    border-radius: 10px !important;
}

/* Keep the sidebar reopen button visible */
[data-testid="stSidebarCollapsedControl"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    pointer-events: auto !important;
    z-index: 999999 !important;
}

/* Keep the Streamlit header available */
[data-testid="stHeader"] {
    display: block !important;
    visibility: visible !important;
    background: transparent !important;
}

</style>
""", unsafe_allow_html=True)


# ---------------- PDF PROCESSING ----------------

@st.cache_resource
def process_pdf(pdf_bytes):

    pages = extract_text_from_pdf(pdf_bytes)

    chunks = create_chunks(pages)

    texts = [chunk["text"] for chunk in chunks]

    embeddings = create_embeddings(texts)

    index = create_faiss_index(embeddings)

    return pages, chunks, index


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown('<div class="brand">✦ NeuraPDF</div>',
                unsafe_allow_html=True)

    st.markdown(
        '<p class="sidebar-text">Your intelligent PDF assistant</p>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### 📄 Your Document")

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"]
    )

    if uploaded_file is not None:

        pdf_bytes = uploaded_file.getvalue()
        pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()

        st.success("PDF selected")

        st.caption(uploaded_file.name)

        if st.button("⚡ Process PDF", use_container_width=True):

            try:
                with st.spinner("Reading and indexing your PDF..."):

                    pages, chunks, index = process_pdf(pdf_bytes)

                    st.session_state.pages = pages
                    st.session_state.chunks = chunks
                    st.session_state.index = index
                    st.session_state.processed_pdf_hash = pdf_hash
                    st.session_state.chat_history = []

                st.success("Your PDF is ready!")

            except Exception as e:
                st.error(f"Processing failed: {e}")

    st.divider()

    st.markdown("### ⚙️ Chat Settings")

    if st.button("🗑️ Clear conversation", use_container_width=True):

        st.session_state.chat_history = []
        st.rerun()

    st.markdown(
        '<p class="sidebar-text">Powered by Gemini AI + FAISS</p>',
        unsafe_allow_html=True
    )


# ---------------- MAIN CONTENT ----------------

st.markdown("""
<div class="hero">
    <div class="hero-title">Chat with your documents.</div>
    <div class="hero-subtitle">
        Upload a PDF, ask questions, and discover information
        instantly with AI-powered document search.
    </div>
</div>
""", unsafe_allow_html=True)


# Check whether the currently selected PDF has been processed

is_processed = (
    uploaded_file is not None
    and st.session_state.get("processed_pdf_hash")
    == hashlib.sha256(uploaded_file.getvalue()).hexdigest()
)


if is_processed:

    pages = st.session_state.pages
    chunks = st.session_state.chunks
    index = st.session_state.index

    # Statistics

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{len(pages)}</div>
            <div class="stat-label">PDF Pages</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{len(chunks)}</div>
            <div class="stat-label">Text Chunks</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{index.ntotal}</div>
            <div class="stat-label">FAISS Vectors</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">💬 Ask your document</div>',
        unsafe_allow_html=True
    )

    # Initialize chat history

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display conversation

    if not st.session_state.chat_history:

        st.info("👋 Your document is ready! Ask your first question below.")

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.write(message["content"])

    # Chat input

    question = st.chat_input("Ask anything about your PDF...")

    if question:

        try:

            st.session_state.chat_history.append({
                "role": "user",
                "content": question
            })

            with st.spinner("Searching your document..."):

                query_embedding = create_query_embedding(question)

                retrieved_chunks = search_similar_chunks(
                    query_embedding,
                    index,
                    chunks,
                    top_k=3
                )

                answer = generate_answer(
                    question,
                    retrieved_chunks
                )

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer
            })

            st.rerun()

        except Exception as e:
            st.error(f"Something went wrong: {e}")

else:

    st.markdown("""
    <div style="
        background:#151a2a;
        border:1px solid #292f45;
        border-radius:16px;
        padding:35px;
        text-align:center;
        margin-top:25px;
    ">
        <div style="font-size:45px;">📚</div>
        <h3>Ready to explore your PDFs?</h3>
        <p style="color:#a6a9bd;">
            Upload a document using the sidebar and click
            Process PDF to start chatting with your document.
        </p>
    </div>
    """, unsafe_allow_html=True)
