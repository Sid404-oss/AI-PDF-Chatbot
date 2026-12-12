
import streamlit as st
import hashlib

from pdf_reader import extract_text_from_pdf
from chunking import create_chunks
from embeddings import create_embeddings, create_query_embedding
from vector_store import create_faiss_index, search_similar_chunks
from chatbot import generate_answer


# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="NeuraPDF",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# LIGHT THEME - CENTRALIZED COLORS
# ==================================================

st.markdown("""

<style>

/* THEME */
:root {
    --bg: #100D10;
    --card: #1A1418;
    --card2: #24191F;
    --red: #B4233F;
    --red-hover: #D12F50;
    --text: #F8F1F3;
    --muted: #C6AEB5;
    --border: #51212D;
}

/* MAIN */
.stApp,
[data-testid="stAppViewContainer"] {
    background: var(--bg);
    color: var(--text);
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4, h5, h6,
[data-testid="stMarkdownContainer"] {
    color: var(--text);
}

p, label, li {
    color: var(--muted);
}

hr {
    border-color: var(--border);
}

[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

/* SIDEBAR */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {
    background: #171115;
    border-right: 1px solid var(--border);
}

.brand {
    font-size: 27px;
    font-weight: 800;
    color: #F05270;
    padding: 15px 0 5px;
}

.sidebar-text {
    color: var(--muted) !important;
    font-size: 13px;
}

[data-testid="stSidebar"] h3 {
    color: var(--text) !important;
}

/* SIDEBAR ARROW */
[data-testid="stSidebarCollapsedControl"] span[data-testid="stIconMaterial"],
[data-testid="stSidebarCollapseButton"] span[data-testid="stIconMaterial"] {
    color: #F05270 !important;
}

/* HERO */
.hero {
    background:
        radial-gradient(circle at 90% 10%, rgba(180,35,63,0.25), transparent 38%),
        linear-gradient(120deg, #21151B, #171115);
    border: 1px solid var(--border);
    padding: 38px;
    border-radius: 22px;
    margin-bottom: 28px;
    box-shadow: 0 10px 35px rgba(0,0,0,0.25);
}

.hero-title {
    font-size: 36px;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.25;
    margin-bottom: 12px;
}

.hero-subtitle {
    color: var(--muted);
    font-size: 15px;
    line-height: 1.7;
}

/* UPLOAD CARD */
.st-key-upload_card {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 20px !important;
    padding: 24px !important;
    box-shadow: 0 8px 25px rgba(0,0,0,0.2);
}

.upload-heading {
    font-size: 21px;
    font-weight: 750;
    color: var(--text);
}

.upload-description {
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 18px;
}

/* FILE UPLOADER */
div[data-testid="stFileUploader"] {
    background: #21171C;
    border: 1px dashed #A83A52;
    border-radius: 14px;
    padding: 15px;
}

div[data-testid="stFileUploader"] section {
    background: transparent;
}

div[data-testid="stFileUploader"] label,
div[data-testid="stFileUploader"] small {
    color: #E5B6C0 !important;
}

div[data-testid="stFileUploader"] button {
    background: var(--red) !important;
    color: white !important;
    border: none !important;
    border-radius: 9px !important;
}

div[data-testid="stFileUploader"] button * {
    color: white !important;
}

/* BUTTONS */
.stButton > button {
    background: var(--red);
    color: white !important;
    border: 1px solid var(--red);
    border-radius: 11px;
    font-weight: 700;
    padding: 11px 18px;
    box-shadow: 0 4px 14px rgba(180,35,63,0.2);
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: var(--red-hover);
    border-color: var(--red-hover);
    transform: translateY(-2px);
}

/* STATISTICS */
.stat-card {
    background: var(--card);
    border: 1px solid var(--border);
    padding: 20px;
    border-radius: 16px;
    text-align: center;
    box-shadow: 0 5px 20px rgba(0,0,0,0.15);
}

.stat-number {
    font-size: 29px;
    font-weight: 800;
    color: #F05270;
}

.stat-label {
    color: var(--muted);
    font-size: 13px;
    margin-top: 4px;
}

/* SECTION HEADINGS */
.section-title {
    font-size: 21px;
    font-weight: 750;
    color: var(--text);
    margin: 28px 0 16px;
}

/* CHAT */
div[data-testid="stChatMessage"] {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 15px;
    margin-bottom: 12px;
}

/* CHAT INPUT */
div[data-testid="stChatInput"] {
    background: transparent !important;
}

div[data-testid="stChatInput"] > div {
    background: var(--card) !important;
    border: 1px solid #763044 !important;
    border-radius: 14px !important;
}

div[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: var(--text) !important;
    -webkit-text-fill-color: var(--text) !important;
}

div[data-testid="stChatInput"] textarea::placeholder {
    color: #B99DA5 !important;
    -webkit-text-fill-color: #B99DA5 !important;
}

div[data-testid="stChatInput"] button {
    background: var(--red) !important;
    color: white !important;
}

/* OTHER INPUTS */
.stTextInput input,
.stTextArea textarea,
.stNumberInput input {
    background: var(--card2) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}

/* SELECT BOXES */
[data-baseweb="select"] > div {
    background: var(--card2) !important;
    border-color: var(--border) !important;
}

[data-baseweb="select"] span {
    color: var(--text) !important;
}

/* EMPTY STATE */
.empty-state {
    background: linear-gradient(145deg, #21171C, #171115);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 30px 20px;
    text-align: center;
    margin-top: 25px;
}

.empty-state h3 {
    color: white !important;
}

.empty-state p {
    color: var(--muted) !important;
    font-size: 14px;
    line-height: 1.7;
}

/* ALERTS */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* MOBILE */
@media screen and (max-width: 768px) {
    .block-container {
        padding: 3rem 1rem 2rem !important;
    }

    .hero {
        padding: 24px 20px;
        border-radius: 17px;
    }

    .hero-title {
        font-size: 27px;
    }

    .hero-subtitle {
        font-size: 13px;
    }

    .st-key-upload_card {
        padding: 16px !important;
    }

    .upload-heading {
        font-size: 19px;
    }

    .stat-card {
        padding: 13px 5px;
    }

    .stat-number {
        font-size: 22px;
    }

    .stat-label {
        font-size: 10px;
    }

    .section-title {
        font-size: 19px;
    }

    div[data-testid="stChatMessage"] {
        padding: 11px;
    }

    .empty-state {
        padding: 20px;
    }
}

</style>

""", unsafe_allow_html=True)


# ==================================================
# SESSION STATE
# ==================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "processed_pdf_hash" not in st.session_state:
    st.session_state.processed_pdf_hash = None


# ==================================================
# PDF PROCESSING
# ==================================================

@st.cache_resource
def process_pdf(pdf_bytes):

    pages = extract_text_from_pdf(pdf_bytes)

    chunks = create_chunks(pages)

    texts = [chunk["text"] for chunk in chunks]

    embeddings = create_embeddings(texts)

    index = create_faiss_index(embeddings)

    return pages, chunks, index


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">✦ NeuraPDF</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="sidebar-text">Your intelligent PDF assistant</p>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### ⚙️ Chat Settings")

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.divider()

    st.markdown(
        '<p class="sidebar-text">Powered by Gemini AI + FAISS</p>',
        unsafe_allow_html=True
    )


# ==================================================
# HERO
# ==================================================

st.markdown("""
<div class="hero">
    <div class="hero-title">Chat with your documents.</div>
    <div class="hero-subtitle">
        Your knowledge, unlocked with AI.
        Upload a PDF, ask questions, and discover information
        instantly with intelligent document search.
    </div>
</div>
""", unsafe_allow_html=True)


# ==================================================
# UPLOAD SECTION
# ==================================================

with st.container(border=True, key="upload_card"):

    st.markdown(
        '<div class="upload-heading">📄 Upload your document</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="upload-description">'
        'Choose a PDF document to start your AI-powered conversation.'
        '</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Drop your PDF here or browse your files",
        type=["pdf"],
        help="Upload a PDF document."
    )

    pdf_bytes = None
    pdf_hash = None

    if uploaded_file is not None:

        pdf_bytes = uploaded_file.getvalue()
        pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()

        st.success(f"PDF selected: {uploaded_file.name}")

        if st.button("⚡ Process PDF", use_container_width=True):

            try:
                with st.spinner("Reading, understanding and indexing your PDF..."):

                    pages, chunks, index = process_pdf(pdf_bytes)

                    st.session_state.pages = pages
                    st.session_state.chunks = chunks
                    st.session_state.index = index

                    st.session_state.processed_pdf_hash = pdf_hash
                    st.session_state.chat_history = []

                st.success("Your PDF is ready to explore!")
                st.rerun()

            except Exception as e:
                st.error(f"Processing failed: {e}")


# ==================================================
# CHECK PROCESSED PDF
# ==================================================

is_processed = (
    uploaded_file is not None
    and st.session_state.processed_pdf_hash == pdf_hash
)


# ==================================================
# PROCESSED PDF INTERFACE
# ==================================================

if is_processed:

    pages = st.session_state.pages
    chunks = st.session_state.chunks
    index = st.session_state.index

    # DOCUMENT STATISTICS

    st.markdown(
        '<div class="section-title">📊 Document Overview</div>',
        unsafe_allow_html=True
    )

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

    # CHAT SECTION

    st.markdown(
        '<div class="section-title">💬 Ask your document</div>',
        unsafe_allow_html=True
    )

    if not st.session_state.chat_history:
        st.info("👋 Your document is ready! Ask your first question below.")

    # DISPLAY CHAT HISTORY

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.write(message["content"])

    # CHAT INPUT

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


# ==================================================
# EMPTY STATE
# ==================================================

else:

    st.markdown("""
    <div class="empty-state">
        <div style="font-size: 45px;">📚</div>
        <h3>Ready to explore your PDFs?</h3>
        <p>
            Upload your document above and click Process PDF.
            Your AI assistant will be ready to answer your questions.
        </p>
    </div>
    """, unsafe_allow_html=True)
