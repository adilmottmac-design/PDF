"""
Streamlit RAG App: Chat with any PDF
------------------------------------
How it works (the RAG pipeline):
  1. Read the PDF page by page (pypdf).
  2. Split each page into small overlapping chunks (800 chars, 100 overlap).
  3. Turn every chunk into an embedding (sentence-transformers, all-MiniLM-L6-v2).
  4. Store the embeddings in a FAISS index for fast similarity search.
  5. For each question: find the top 4 closest chunks, then send them
     plus the question to a Groq-hosted model (you choose it in the sidebar).
  6. The model answers ONLY from those chunks and cites [Page X].
"""

import io

import faiss
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# --------------------------------------------------------------------------
# Settings you can tweak
# --------------------------------------------------------------------------
CHUNK_SIZE = 800          # characters per chunk
CHUNK_OVERLAP = 100       # characters shared between neighbouring chunks
TOP_K = 4                 # how many chunks to retrieve per question
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Models shown in the sidebar dropdown. The first one is the default.
# Groq retires models from time to time. If one stops working, pick
# "Other (type model name)" in the dropdown and type a current model ID
# from https://console.groq.com/docs/models
MODEL_OPTIONS = [
    "openai/gpt-oss-20b",    # fast and cheap, good default
    "openai/gpt-oss-120b",   # bigger and stronger, a bit slower
]
CUSTOM_MODEL_LABEL = "Other (type model name)"

NOT_FOUND_MESSAGE = "I could not find this information in the uploaded document"

SYSTEM_PROMPT = f"""You are a careful assistant that answers questions about an uploaded PDF.

Rules you must follow:
1. Use ONLY the context provided in the user message. Never use outside knowledge.
2. Every chunk in the context starts with a page tag like [Page 3]. When you state a fact,
   cite the page it came from, for example: "The warranty lasts two years [Page 3]."
3. If the answer is not in the context, reply exactly with:
   "{NOT_FOUND_MESSAGE}."
4. Keep answers clear and concise. Do not guess or make things up."""


# --------------------------------------------------------------------------
# Page configuration (must be the first Streamlit command)
# --------------------------------------------------------------------------
st.set_page_config(page_title="Chat with your PDF", page_icon="📄", layout="wide")
st.title("📄 Chat with your PDF (RAG)")
st.caption("Upload a PDF in the sidebar, then ask questions about its content.")


# --------------------------------------------------------------------------
# Cached helpers
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():
    """Load the sentence-transformers model once and reuse it on every rerun."""
    return SentenceTransformer(EMBEDDING_MODEL)


def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Cut a long string into overlapping pieces.

    Example with chunk_size=800 and overlap=100: chunks start at
    0, 700, 1400, ... so each chunk repeats the last 100 characters
    of the previous one. This avoids cutting a sentence's meaning in half.
    """
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(text), step):
        piece = text[start:start + chunk_size].strip()
        if piece:
            chunks.append(piece)
    return chunks


def extract_chunks(file_bytes):
    """Read the PDF page by page and return a list of '[Page X] ...' chunks.

    Empty or scanned (image-only) pages return no text, so we simply skip them.
    """
    reader = PdfReader(io.BytesIO(file_bytes))
    all_chunks = []
    skipped_pages = 0

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""  # a broken page should never crash the whole app

        text = " ".join(text.split())  # tidy up whitespace and line breaks
        if not text:
            skipped_pages += 1
            continue

        for piece in split_text(text):
            all_chunks.append(f"[Page {page_number}] {piece}")

    return all_chunks, skipped_pages, len(reader.pages)


@st.cache_resource(show_spinner="Reading PDF and building the search index...")
def build_index(file_bytes, file_name):
    """Build the FAISS index for one PDF.

    Streamlit caches the result using the file bytes and file name, so:
      - asking many questions about the same PDF reuses the index instantly
      - uploading a different PDF rebuilds the index automatically
    """
    chunks, skipped_pages, total_pages = extract_chunks(file_bytes)
    if not chunks:
        return None, [], skipped_pages, total_pages

    model = load_embedding_model()
    # normalize_embeddings=True makes inner product equal to cosine similarity
    embeddings = model.encode(
        chunks, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])  # exact search, great for small docs
    index.add(embeddings)
    return index, chunks, skipped_pages, total_pages


def retrieve_chunks(question, index, chunks, k=TOP_K):
    """Return the k chunks most similar to the question."""
    model = load_embedding_model()
    query_vector = model.encode(
        [question], normalize_embeddings=True, convert_to_numpy=True
    ).astype("float32")
    _, ids = index.search(query_vector, min(k, len(chunks)))
    return [chunks[i] for i in ids[0] if i != -1]


def ask_groq(api_key, model_name, question, retrieved_chunks):
    """Send the retrieved context and the question to Groq and return the answer."""
    client = Groq(api_key=api_key)
    context = "\n\n".join(retrieved_chunks)
    user_message = f"Context:\n{context}\n\nQuestion: {question}"

    response = client.chat.completions.create(
        model=model_name,
        temperature=0.1,  # low temperature = focused, factual answers
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content


def show_chunks(retrieved_chunks):
    """Teaching feature: show exactly which chunks were sent to the model."""
    with st.expander("🔍 View Retrieved RAG Chunks"):
        for number, chunk in enumerate(retrieved_chunks, start=1):
            st.markdown(f"**Chunk {number}**")
            st.text(chunk)


# --------------------------------------------------------------------------
# Sidebar: PDF upload, API key and model choice
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Setup")

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    # Look for the key in Streamlit secrets first (used on Streamlit Cloud).
    # If there is no secrets file or no key, fall back to a password box.
    groq_api_key = None
    try:
        groq_api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        groq_api_key = None

    if groq_api_key:
        st.success("GROQ_API_KEY loaded from secrets ✅")
    else:
        groq_api_key = st.text_input(
            "GROQ_API_KEY",
            type="password",
            help="Get a free key at console.groq.com",
        )

    # Model picker: choose from the list, or type your own model ID
    choice = st.selectbox(
        "🤖 Groq model",
        MODEL_OPTIONS + [CUSTOM_MODEL_LABEL],
        help="You can switch models at any time, even in the middle of a chat.",
    )
    if choice == CUSTOM_MODEL_LABEL:
        selected_model = st.text_input(
            "Model ID", placeholder="for example: openai/gpt-oss-20b"
        ).strip()
    else:
        selected_model = choice

    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()


# --------------------------------------------------------------------------
# Chat history lives in st.session_state so it survives Streamlit reruns
# --------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_file" not in st.session_state:
    st.session_state.current_file = None

# Nothing to do until a PDF is uploaded
if uploaded_file is None:
    st.info("👈 Upload a PDF in the sidebar to get started.")
    st.stop()

# Start a fresh chat whenever a different PDF is uploaded
file_bytes = uploaded_file.getvalue()
file_id = (uploaded_file.name, len(file_bytes))
if st.session_state.current_file != file_id:
    st.session_state.current_file = file_id
    st.session_state.messages = []

# Build (or fetch from cache) the FAISS index for this PDF
try:
    index, chunks, skipped_pages, total_pages = build_index(file_bytes, uploaded_file.name)
except Exception as error:
    st.error(f"Could not read this PDF: {error}")
    st.stop()

if index is None:
    st.error(
        "No readable text found in this PDF. It may be scanned images only. "
        "Try a PDF with selectable text."
    )
    st.stop()

st.sidebar.success(f"Indexed {len(chunks)} chunks from {total_pages} pages")
if skipped_pages:
    st.sidebar.warning(f"Skipped {skipped_pages} empty or scanned page(s)")

# --------------------------------------------------------------------------
# Show the earlier conversation
# --------------------------------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("chunks"):
            if message.get("model"):
                st.caption(f"Model: {message['model']}")
            show_chunks(message["chunks"])

# --------------------------------------------------------------------------
# Handle a new question
# --------------------------------------------------------------------------
question = st.chat_input("Ask a question about your PDF...")

if question:
    # Show and store the user's question
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not groq_api_key:
            st.warning("Please enter your GROQ_API_KEY in the sidebar.")
            st.stop()
        if not selected_model:
            st.warning("Please type a model ID in the sidebar.")
            st.stop()

        with st.spinner(f"Searching the document and asking {selected_model}..."):
            try:
                retrieved = retrieve_chunks(question, index, chunks, k=TOP_K)
                answer = ask_groq(groq_api_key, selected_model, question, retrieved)
            except Exception as error:
                st.error(f"Something went wrong: {error}")
                st.stop()

        st.markdown(answer)
        st.caption(f"Model: {selected_model}")
        show_chunks(retrieved)

    # Save the assistant reply (with its chunks and model) so it shows again on rerun
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "chunks": retrieved, "model": selected_model}
    )
