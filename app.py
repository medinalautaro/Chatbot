import streamlit as st
import os
from dotenv import load_dotenv
from pathlib import Path
from pinecone import Pinecone, ServerlessSpec
from groq import Groq
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import docx

load_dotenv()

PINECONE_API_KEY    = os.environ["PINECONE_API_KEY"]
GROQ_API_KEY        = os.environ["GROQ_API_KEY"]
PINECONE_INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "cv-index")

pc = Pinecone(api_key=PINECONE_API_KEY)
groq_client = Groq(api_key=GROQ_API_KEY)
embedding_model = SentenceTransformer("jinaai/jina-embeddings-v2-small-en")
EMB_DIM = embedding_model.get_sentence_embedding_dimension()

def ensure_index():
    if PINECONE_INDEX_NAME not in pc.list_indexes().names():
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMB_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

def load_text_from_bytes(file, suffix: str) -> str:
    if suffix == ".pdf":
        reader = PdfReader(file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    elif suffix == ".docx":
        doc = docx.Document(file)
        return "\n".join(p.text for p in doc.paragraphs)
    elif suffix == ".txt":
        return file.read().decode("utf-8", errors="ignore")
    else:
        return ""

def chunk_text(text: str, max_chars: int = 600):
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks = []
    cur = ""
    idx = 0
    for p in paragraphs:
        if len(cur) + len(p) + 1 > max_chars:
            chunks.append((cur, idx))
            idx += 1
            cur = p
        else:
            cur = p if not cur else cur + " " + p
    if cur:
        chunks.append((cur, idx))
    return chunks

def embed(texts):
    return embedding_model.encode(texts).tolist()

def index_cv_text(text: str):
    ensure_index()
    index = pc.Index(PINECONE_INDEX_NAME)
    chunks = chunk_text(text)
    if not chunks:
        return 0

    texts = [c[0] for c in chunks]
    ids = [f"cv-{i}" for _, i in chunks]
    vectors = embed(texts)
    to_upsert = [
        (ids[i], vectors[i], {"text": texts[i], "source": "cv"})
        for i in range(len(texts))
    ]
    index.upsert(vectors=to_upsert)
    return len(chunks)

def answer_question(question: str, top_k: int = 5):
    index = pc.Index(PINECONE_INDEX_NAME)
    q_vec = embed([question])[0]
    res = index.query(vector=q_vec, top_k=top_k, include_metadata=True)
    ctx = []
    for m in res["matches"]:
        t = m.get("metadata", {}).get("text", "")
        if t:
            ctx.append(t)
    context_block = "\n\n---\n\n".join(ctx)
    system_prompt = (
        "You are an assistant that answers questions about a candidate's resume (CV). "
        "Use ONLY the provided context. If something is not in the CV, say you don't know."
    )
    user_prompt = (
        f"Here is the candidate CV context:\n\n{context_block}\n\n"
        f"Question: {question}"
    )
    resp = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content

def get_most_similar_chunk(question: str, top_k: int = 1):
    """
    Devuelve el chunk más cercano a la pregunta según similaridad coseno
    usando el índice de Pinecone.
    """
    index = pc.Index(PINECONE_INDEX_NAME)

    q_vec = embed([question])[0]

    res = index.query(
        vector=q_vec,
        top_k=top_k,
        include_metadata=True
    )

    if not res["matches"]:
        return None

    best = res["matches"][0]
    meta = best.get("metadata", {})

    return {
        "id": best.get("id"),
        "score": best.get("score"),              
        "text": meta.get("text", ""),
        "raw_match": best,                      
    }


st.title("Chatbot")

uploaded = st.file_uploader("Subí tu CV (PDF / DOCX / TXT)", type=["pdf", "docx", "txt"])

if uploaded is not None:
    suffix = "." + uploaded.name.split(".")[-1].lower()
    text = load_text_from_bytes(uploaded, suffix)
    if not text.strip():
        st.error("No se pudo leer texto del CV.")
    else:
        if st.button("Indexar CV en Pinecone"):
            n = index_cv_text(text)
            st.success(f"CV indexado con {n} chunks.")

question = st.text_input("Pregunta sobre el CV:")

if question:
    if st.button("Preguntar"):
        answer = answer_question(question)

        most_similar = get_most_similar_chunk(question, top_k=1)

        st.markdown("### Respuesta")
        st.write(answer)

        if most_similar is not None:
            with st.expander("🔍 Ver chunk más similar (contexto usado)"):
                st.write(f"**ID:** {most_similar['id']}")
                st.write(f"**Score coseno:** {most_similar['score']:.4f}")
                st.markdown("---")
                st.write(most_similar["text"])
        else:
            st.info("No se encontraron chunks en el índice para esta pregunta.")
