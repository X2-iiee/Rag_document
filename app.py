import os
import tempfile
import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & CUSTOM VIBRANT UI / ANIMATIONS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="DocuPulse AI | RAG PDF Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes floatPulse {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-4px); }
}

@keyframes fadeInSlide {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: translateY(0); }
}

.hero-banner {
    background: linear-gradient(-45deg, #6366f1, #ec4899, #8b5cf6, #06b6d4);
    background-size: 300% 300%;
    animation: gradientShift 10s ease infinite;
    padding: 2rem 2.2rem;
    border-radius: 18px;
    color: #ffffff;
    margin-bottom: 1.5rem;
    box-shadow: 0 12px 32px rgba(99, 102, 241, 0.28);
}

.hero-banner h1 {
    margin: 0 0 0.4rem 0;
    font-size: clamp(1.6rem, 3vw, 2.35rem);
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #ffffff;
}

.hero-banner p {
    margin: 0;
    font-size: clamp(0.92rem, 1.4vw, 1.05rem);
    opacity: 0.94;
    line-height: 1.5;
}

.status-pill {
    display: inline-block;
    padding: 0.32rem 0.85rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    margin-top: 0.85rem;
    background: rgba(255, 255, 255, 0.2);
    backdrop-filter: blur(8px);
    animation: floatPulse 3s ease-in-out infinite;
}

.metric-card {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.12), rgba(236, 72, 153, 0.10));
    border: 1px solid rgba(139, 92, 246, 0.3);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    text-align: center;
    animation: fadeInSlide 0.5s ease-out;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}

.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 20px rgba(139, 92, 246, 0.2);
}

.metric-value {
    font-size: 1.5rem;
    font-weight: 800;
    background: linear-gradient(90deg, #6366f1, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.metric-label {
    font-size: 0.8rem;
    font-weight: 600;
    opacity: 0.8;
    margin-top: 0.2rem;
}

div.stButton > button {
    background: linear-gradient(90deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.6rem 1.25rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    transition: all 0.25s ease;
    box-shadow: 0 4px 14px rgba(168, 85, 247, 0.35);
    width: 100%;
}

div.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 22px rgba(236, 72, 153, 0.45);
    color: white;
}

[data-testid="stChatMessage"] {
    animation: fadeInSlide 0.35s ease-out;
    border-radius: 14px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.6rem;
}

[data-testid="stSidebar"] {
    border-right: 1px solid rgba(139, 92, 246, 0.2);
}

@media (max-width: 768px) {
    .hero-banner {
        padding: 1.35rem 1.2rem;
        border-radius: 14px;
    }
    .metric-card {
        margin-bottom: 0.6rem;
    }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. CACHED EMBEDDING MODEL (OPEN-SOURCE HUGGINGFACE)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_embeddings():
    """Loads the open-source SentenceTransformers embedding model once."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

# -----------------------------------------------------------------------------
# 3. PDF EXTRACTION, CHUNKING & FAISS VECTOR INDEXING
# -----------------------------------------------------------------------------
def extract_pdf_text(uploaded_file) -> tuple[str, int]:
    """Extracts text and page count from an uploaded PDF file."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name

    try:
        reader = PdfReader(tmp_path)
        pages_text = []
        for idx, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages_text.append(f"[Page {idx + 1}]\n{text}")
        return "\n\n".join(pages_text), len(reader.pages)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def build_faiss_vectorstore(raw_text: str, chunk_size: int = 1000, chunk_overlap: int = 200):
    """Splits text into chunks, tokenizes/embeds via HuggingFace, and stores in FAISS."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(raw_text)
    if not chunks:
        return None, 0

    embeddings = load_embeddings()
    vector_store = FAISS.from_texts(texts=chunks, embedding=embeddings)
    return vector_store, len(chunks)

# -----------------------------------------------------------------------------
# 4. RAG GENERATION WITH GROQ OPEN-SOURCE MODELS
# -----------------------------------------------------------------------------
def generate_rag_answer(question: str, vector_store: FAISS, api_key: str, model_name: str, top_k: int = 4):
    """Retrieves top-k relevant chunks from FAISS and generates an answer using Groq."""
    retrieved_docs = vector_store.similarity_search(question, k=top_k)
    context_text = "\n\n---\n\n".join([doc.page_content for doc in retrieved_docs])

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert AI document assistant. Answer the user's question strictly using "
            "the provided PDF context below. Cite page numbers when available. If the answer is "
            "not found in the context, clearly say so instead of guessing.\n\n"
            "Context:\n{context}"
        ),
        ("human", "{question}"),
    ])

    llm = ChatGroq(
        groq_api_key=api_key,
        model_name=model_name,
        temperature=0.2,
        max_tokens=2048,
    )

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context_text, "question": question})
    return answer, retrieved_docs

# -----------------------------------------------------------------------------
# 5. SESSION STATE INITIALIZATION
# -----------------------------------------------------------------------------
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "doc_stats" not in st.session_state:
    st.session_state.doc_stats = {"filename": None, "pages": 0, "chunks": 0}
if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------------------------------------------------------------
# 6. SIDEBAR: API KEY FALLBACK, MODEL SELECTOR & PDF UPLOAD
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Control Center")
    st.caption("Configure your Groq API key, open-source model, and knowledge base.")

    default_api_key = ""
    try:
        default_api_key = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))
    except Exception:
        default_api_key = os.getenv("GROQ_API_KEY", "")

    st.markdown("### 🔑 Groq API Key")
    user_api_key = st.text_input(
        "Override API Key (Optional)",
        type="password",
        placeholder="gsk_... (leave blank to use default)",
        help="Uses the pre-configured app key automatically. Enter your own key if the default hits rate limits or fails.",
    )

    active_api_key = user_api_key.strip() if user_api_key.strip() else default_api_key

    if user_api_key.strip():
        st.success("✅ Using your custom Groq API Key")
    elif default_api_key:
        st.info("🔒 Using pre-applied default API Key")
    else:
        st.warning("⚠️ No pre-applied key found. Please paste a Groq API key above.")

    st.markdown("### 🤖 Open-Source Model")
    preset_models = [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "Custom Model ID...",
    ]
    selected_option = st.selectbox(
        "Choose a Groq Open-Source Model",
        options=preset_models,
        index=0,
    )

    if selected_option == "Custom Model ID...":
        active_model = st.text_input(
            "Enter Custom Groq Model ID",
            value="openai/gpt-oss-120b",
            help="Paste any active open-source model ID from console.groq.com/docs/models",
        ).strip()
    else:
        active_model = st.text_input(
            "Model Name (Editable)",
            value=selected_option,
            help="You can directly edit or type any Groq-supported model ID here.",
        ).strip()

    with st.expander("🛠️ Advanced RAG Tuning"):
        chunk_size = st.slider("Chunk Size (characters)", 400, 2000, 1000, 100)
        chunk_overlap = st.slider("Chunk Overlap", 50, 500, 200, 50)
        top_k = st.slider("Retrieved Chunks (Top-K)", 2, 8, 4, 1)

    st.markdown("---")
    st.markdown("### 📄 Upload PDF Document")
    uploaded_pdf = st.file_uploader(
        "Drop a PDF file here",
        type=["pdf"],
        help="Text is extracted locally, embedded with MiniLM, and indexed in FAISS.",
    )

    if uploaded_pdf is not None:
        if st.button("🚀 Process & Index PDF"):
            with st.spinner("Extracting text, chunking & building FAISS index..."):
                raw_text, total_pages = extract_pdf_text(uploaded_pdf)
                if not raw_text.strip():
                    st.error("❌ Could not extract readable text from this PDF (it may be a scanned image).")
                else:
                    vstore, total_chunks = build_faiss_vectorstore(
                        raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
                    )
                    st.session_state.vector_store = vstore
                    st.session_state.doc_stats = {
                        "filename": uploaded_pdf.name,
                        "pages": total_pages,
                        "chunks": total_chunks,
                    }
                    st.session_state.messages = []
                    st.success(f"✨ Indexed {total_chunks} chunks from {total_pages} pages!")

    if st.session_state.vector_store is not None:
        if st.button("🗑️ Clear Chat & Index"):
            st.session_state.vector_store = None
            st.session_state.doc_stats = {"filename": None, "pages": 0, "chunks": 0}
            st.session_state.messages = []
            st.rerun()

# -----------------------------------------------------------------------------
# 7. MAIN WORKSPACE: HERO BANNER, LIVE STATS & INTERACTIVE CHAT
# -----------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <h1>⚡ DocuPulse AI — Open-Source RAG Studio</h1>
        <p>Upload any PDF, index it locally with HuggingFace Embeddings + FAISS, and chat at lightning speed using Groq open-source models.</p>
        <div class="status-pill">🧠 Active Model: <strong>{active_model or "Not Set"}</strong></div>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2, col3 = st.columns(3)
stats = st.session_state.doc_stats
with col1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{stats['filename'][:18] + '...' if stats['filename'] and len(stats['filename']) > 18 else (stats['filename'] or 'No PDF')}</div>
            <div class="metric-label">ACTIVE DOCUMENT</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{stats['pages']}</div>
            <div class="metric-label">PAGES EXTRACTED</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{stats['chunks']}</div>
            <div class="metric-label">FAISS VECTOR CHUNKS</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

if not st.session_state.messages:
    if st.session_state.vector_store is None:
        st.info("👈 **Step 1:** Upload a PDF in the sidebar and click **Process & Index PDF** to start chatting.")
    else:
        st.success(f"✅ **{stats['filename']}** is indexed and ready! Ask any question below.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 View Retrieved FAISS Context Chunks"):
                for i, src in enumerate(msg["sources"], 1):
                    st.markdown(f"**Chunk {i}:**")
                    st.caption(src)

user_query = st.chat_input("Ask a question about your uploaded PDF...")

if user_query:
    if not active_api_key:
        st.error("🔑 Please provide a Groq API key in the sidebar (or configure `GROQ_API_KEY` in Streamlit Secrets).")
    elif not active_model:
        st.error("🤖 Please enter a valid Groq open-source model name in the sidebar.")
    elif st.session_state.vector_store is None:
        st.warning("📄 Please upload and process a PDF document first from the sidebar.")
    else:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner(f"Searching FAISS & querying {active_model}..."):
                try:
                    answer, docs = generate_rag_answer(
                        question=user_query,
                        vector_store=st.session_state.vector_store,
                        api_key=active_api_key,
                        model_name=active_model,
                        top_k=top_k,
                    )
                    st.markdown(answer)
                    source_snippets = [d.page_content for d in docs]
                    with st.expander("📚 View Retrieved FAISS Context Chunks"):
                        for i, src in enumerate(source_snippets, 1):
                            st.markdown(f"**Chunk {i}:**")
                            st.caption(src)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": source_snippets,
                    })
                except Exception as err:
                    st.error(
                        f"⚠️ **Groq API Error:** `{err}`\n\n"
                        "💡 *Tip: If the pre-applied API key reached its rate limit or expired, "
                        "paste your personal Groq API key in the sidebar and try again.*"
                    )
