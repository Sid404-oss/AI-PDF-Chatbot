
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

/* MAIN BACKGROUND */

.stApp {
    background:
        radial-gradient(ellipse at 10% 5%, rgba(112, 70, 219, 0.18), transparent 35%),
        radial-gradient(ellipse at 90% 15%, rgba(37, 99, 235, 0.16), transparent 35%),
        linear-gradient(135deg, #090D1C, #0D1023 55%, #090D1C);
    background-attachment: fixed;
    color: #F1F1F7;
}

/* PAGE WIDTH */

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #11152A, #0D1020);
    border-right: 1px solid rgba(167, 139, 250, 0.15);
}

.brand {
    font-size: 27px;
    font-weight: 800;
    background: linear-gradient(90deg, #C4B5FD, #818CF8, #60A5FA);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    padding: 15px 0 5px;
}

.sidebar-text {
    color: #AAA6CA;
    font-size: 13px;
}

/* HERO */

.hero {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(circle at 85% 10%, rgba(124, 58, 237, 0.32), transparent 35%),
        linear-gradient(120deg, #171936, #24204A, #17254A);
    border: 1px solid rgba(167, 139, 250, 0.28);
    padding: 38px;
    border-radius: 22px;
    margin-bottom: 28px;
    box-shadow: 0 12px 45px rgba(0, 0, 0, 0.2);
}

.hero-title {
    font-size: 36px;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.25;
    margin-bottom: 12px;
}

.hero-subtitle {
    color: #C4C2DE;
    font-size: 15px;
    line-height: 1.7;
}

/* UPLOAD CARD */

.st-key-upload_card {
    background: linear-gradient(145deg,
        rgba(31, 30, 66, 0.95),
        rgba(20, 25, 49, 0.96)) !important;
    border: 1px solid rgba(129, 112, 201, 0.55) !important;
    border-radius: 20px !important;
    padding: 24px !important;
    box-shadow:
        0 0 25px rgba(112, 70, 219, 0.10),
        inset 0 0 20px rgba(112, 70, 219, 0.04);
}

.upload-heading {
    font-size: 21px;
    font-weight: 750;
    color: white;
    margin-bottom: 5px;
}

.upload-description {
    color: #AAA6CA;
    font-size: 13px;
    margin-bottom: 18px;
}

/* FILE UPLOADER */

div[data-testid="stFileUploader"] {
    background: rgba(13, 17, 37, 0.8);
    border: 1px dashed #8170C9;
    border-radius: 14px;
    padding: 15px;
    transition: 0.25s ease;
}

div[data-testid="stFileUploader"]:hover {
    border-color: #C4B5FD;
    box-shadow: 0 0 18px rgba(124, 58, 237, 0.15);
}

div[data-testid="stFileUploader"] section {
    background: transparent;
}

div[data-testid="stFileUploader"] label {
    color: #E9D5FF !important;
}

/* BUTTONS */

.stButton > button {
    background: linear-gradient(100deg, #7046DB, #6366F1, #3B82F6);
    background-size: 200% auto;
    color: white !important;
    border: 1px solid rgba(196, 181, 253, 0.2);
    border-radius: 12px;
    font-weight: 700;
    padding: 12px 20px;
    transition: all 0.3s ease;
    box-shadow: 0 5px 18px rgba(112, 70, 219, 0.22);
}

.stButton > button:hover {
    background-position: right center;
    border-color: #C4B5FD;
    transform: translateY(-2px);
    box-shadow: 0 7px 25px rgba(112, 70, 219, 0.35);
}

/* STATISTICS */

.stat-card {
    background: linear-gradient(145deg, #191D38, #14182D);
    border: 1px solid rgba(129, 112, 201, 0.24);
    padding: 20px;
    border-radius: 16px;
    text-align: center;
    box-shadow: 0 5px 20px rgba(0, 0, 0, 0.12);
    transition: 0.25s ease;
}

.stat-card:hover {
    transform: translateY(-3px);
    border-color: rgba(167, 139, 250, 0.65);
}

.stat-number {
    font-size: 29px;
    font-weight: 800;
    background: linear-gradient(90deg, #C4B5FD, #818CF8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.stat-label {
    color: #AAA6CA;
    font-size: 13px;
    margin-top: 4px;
}

/* SECTION HEADINGS */

.section-title {
    font-size: 21px;
    font-weight: 750;
    color: #F1F1F7;
    margin: 28px 0 16px;
}

/* CHAT MESSAGES */

div[data-testid="stChatMessage"] {
    background: linear-gradient(145deg, #191D38, #14182D);
    border: 1px solid rgba(129, 112, 201, 0.22);
    border-radius: 15px;
    padding: 15px;
    margin-bottom: 12px;
}

/* CHAT INPUT */

div[data-testid="stChatInput"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

div[data-testid="stChatInput"] > div {
    background: #171B32 !important;
    border: 1px solid #51418A !important;
    border-radius: 14px !important;
    box-shadow: 0 0 15px rgba(112, 70, 219, 0.08);
}

div[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: white !important;
}

div[data-testid="stChatInput"] button {
    background: linear-gradient(100deg, #7046DB, #6366F1) !important;
    color: white !important;
    border-radius: 10px !important;
}

/* TEXT INPUTS */

.stTextInput input {
    background: #171B32;
    color: white;
    border: 1px solid #51418A;
    border-radius: 10px;
}

/* GENERAL */

h1, h2, h3, p, label {
    color: #F1F1F7;
}

hr {
    border-color: rgba(129, 112, 201, 0.2);
}

#MainMenu, footer {
    visibility: hidden;
}

[data-testid="stHeader"] {
    background: transparent;
}

/* MOBILE RESPONSIVE */

@media screen and (max-width: 768px) {

    .block-container {
        padding: 1rem 1rem 2rem !important;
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
}

/* MOBILE IMPROVEMENTS */

@media screen and (max-width: 768px) {

    .block-container {
        padding-top: 3rem !important;
    }

    /* Upload button contrast */
    div[data-testid="stFileUploader"] button {
        background: linear-gradient(100deg, #7046DB, #6366F1) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
    }

    div[data-testid="stFileUploader"] button * {
        color: #FFFFFF !important;
    }

    /* Upload information */
    div[data-testid="stFileUploader"] small {
        color: #C4B5FD !important;
    }

    /* Compact welcome section */
    .welcome-card {
        padding: 20px !important;
        margin-top: 15px !important;
    }
}
/* SIDEBAR ARROW COLOR */

/* Sidebar open/close buttons */
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stSidebarCollapseButton"] button {
    color: #C4B5FD !important;
}

/* Arrow icon */
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stSidebarCollapseButton"] svg {
    color: #C4B5FD !important;
    fill: none !important;
    stroke: #C4B5FD !important;
}

/* Hover effect */
[data-testid="stSidebarCollapsedControl"] button:hover,
[data-testid="stSidebarCollapseButton"] button:hover {
    background: rgba(124, 58, 237, 0.2) !important;
}

/* FIX MOBILE UPLOAD SIZE TEXT */

div[data-testid="stFileUploader"] 
[data-testid="stFileUploaderDropzone"] * {
    color: #C4B5FD !important;
}

/* Keep upload button text white */
div[data-testid="stFileUploader"] button,
div[data-testid="stFileUploader"] button * {
    color: #FFFFFF !important;
}

/* FORCE SIDEBAR ARROW COLOR */

[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapsedControl"] *,
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapseButton"] * {
    color: #C4B5FD !important;
}

/* Target SVG icons and their paths */

[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stSidebarCollapsedControl"] svg path,
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebarCollapseButton"] svg path {
    color: #C4B5FD !important;
    fill: #C4B5FD !important;
    stroke: #C4B5FD !important;
}

/* Arrow background */

[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stSidebarCollapseButton"] button {
    background-color: rgba(124, 58, 237, 0.18) !important;
}
/* SIDEBAR TOGGLE ARROW */
[data-testid="stSidebarCollapsedControl"] {
    filter: brightness(0) saturate(100%)
            invert(78%) sepia(17%) saturate(1200%)
            hue-rotate(210deg) brightness(105%);
    opacity: 1 !important;
}
</style>
""", unsafe_allow_html=True)


# ---------------- SESSION STATE ----------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "processed_pdf_hash" not in st.session_state:
    st.session_state.processed_pdf_hash = None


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


# ---------------- MAIN HERO ----------------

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


# ---------------- UPLOAD SECTION ----------------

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


# ---------------- CHECK PROCESSED PDF ----------------

is_processed = (
    uploaded_file is not None
    and st.session_state.processed_pdf_hash == pdf_hash
)


# ---------------- PROCESSED PDF INTERFACE ----------------

if is_processed:

    pages = st.session_state.pages
    chunks = st.session_state.chunks
    index = st.session_state.index

    # STATISTICS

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


# ---------------- EMPTY STATE ----------------

else:

    st.markdown("""
    <div style="
        background: linear-gradient(145deg, #191D38, #14182D);
        border: 1px solid rgba(129, 112, 201, 0.25);
        border-radius: 18px;
        padding: 30px 20px;
        text-align: center;
        margin-top: 25px;
    ">
        <div style="font-size: 45px;">📚</div>
        <h3 style="color: white;">Ready to explore your PDFs?</h3>
        <p style="color: #AAA6CA; font-size: 14px; line-height: 1.7;">
            Upload your document above and click Process PDF.
            Your AI assistant will be ready to answer your questions.
        </p>
    </div>
    """, unsafe_allow_html=True)
