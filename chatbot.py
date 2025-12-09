# cv_chatbot.py
import os
from dotenv import load_dotenv
from pathlib import Path

from pinecone import Pinecone, ServerlessSpec
from groq import Groq
from sentence_transformers import SentenceTransformer
import docx

load_dotenv()

PINECONE_API_KEY    = os.environ["PINECONE_API_KEY"]
GROQ_API_KEY        = os.environ["GROQ_API_KEY"]
PINECONE_INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "cv-index")

# 1) Inicializar clientes
pc = Pinecone(api_key=PINECONE_API_KEY)
groq_client = Groq(api_key=GROQ_API_KEY)

# 2) Cargar modelo de embeddings (Jina v2 small en)
print("Cargando modelo de embeddings Jina...")
embedding_model = SentenceTransformer("jinaai/jina-embeddings-v2-small-en")
EMB_DIM = embedding_model.get_sentence_embedding_dimension()


def ensure_index():
    """Crear índice en Pinecone si no existe."""
    existing = pc.list_indexes().names()
    if PINECONE_INDEX_NAME not in existing:
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMB_DIM,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            ),
        )
        print(f"✅ Índice '{PINECONE_INDEX_NAME}' creado")
    else:
        print(f"ℹ️ Índice '{PINECONE_INDEX_NAME}' ya existe")


def load_text_from_file(path: Path) -> str:
    """Leer texto de un CV PDF, DOCX o TXT."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    elif ext == ".docx":
        doc = docx.Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs)
    elif ext == ".txt":
        return path.read_text(encoding="utf-8", errors="ignore")
    else:
        raise ValueError(f"Extensión no soportada: {ext}")


def chunk_text(text: str, max_chars: int = 500) -> list[tuple[str, int]]:
    """Dividir texto largo en chunks de tamaño razonable."""
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks = []
    current = ""
    idx = 0

    for p in paragraphs:
        if len(current) + len(p) + 1 > max_chars:
            chunks.append((current, idx))
            idx += 1
            current = p
        else:
            if current:
                current += " " + p
            else:
                current = p

    if current:
        chunks.append((current, idx))

    return chunks


def embed_texts(texts: list[str]):
    """Obtener embeddings (lista de vectores) usando Jina."""
    return embedding_model.encode(texts, show_progress_bar=False).tolist()


def index_cv(cv_path: str):
    """Procesar un CV y subir sus embeddings a Pinecone."""
    ensure_index()
    index = pc.Index(PINECONE_INDEX_NAME)

    text = load_text_from_file(Path(cv_path))
    chunks = chunk_text(text, max_chars=600)

    if not chunks:
        print("⚠️ No se obtuvo texto del CV")
        return

    texts = [c[0] for c in chunks]
    ids = [f"cv-{i}" for _, i in chunks]
    vectors = embed_texts(texts)

    to_upsert = [
        (ids[i], vectors[i], {"text": texts[i], "source": "cv"})
        for i in range(len(texts))
    ]

    index.upsert(vectors=to_upsert)
    print(f"✅ CV indexado en Pinecone con {len(chunks)} chunks")


def answer_question(question: str, top_k: int = 5) -> str:
    """Buscar en Pinecone y responder con Groq."""
    index = pc.Index(PINECONE_INDEX_NAME)

    q_emb = embed_texts([question])[0]
    res = index.query(
        vector=q_emb,
        top_k=top_k,
        include_metadata=True
    )

    contexts = []
    for m in res["matches"]:
        meta = m.get("metadata", {})
        txt = meta.get("text", "")
        if txt:
            contexts.append(txt)

    context_block = "\n\n---\n\n".join(contexts)

    system_prompt = (
        "You are an assistant that answers questions about a candidate's resume (CV). "
        "Use ONLY the provided context. If something is not in the CV, say you don't know."
    )

    user_prompt = (
        f"Here is the candidate CV context:\n\n{context_block}\n\n"
        f"Question: {question}"
    )

    response = groq_client.chat.completions.create(
        model="llama3-8b-8192",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    # Ejemplo de uso por consola
    cv_path = r"C:\importante\importante\CV Lautaro Medina.pdf"  # <-- CAMBIAR
    
    index_cv(cv_path)

    while True:
        q = input("\nPregunta sobre el CV (o 'salir'): ")
        if q.lower() == "salir":
            break
        ans = answer_question(q)
        print("\n🤖:", ans)
