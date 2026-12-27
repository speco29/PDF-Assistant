import os
from functools import lru_cache

import faiss
import fitz
from dotenv import load_dotenv
from groq import BadRequestError, Groq, NotFoundError
from sentence_transformers import SentenceTransformer

load_dotenv()

LLM_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]


@lru_cache(maxsize=1)
def get_embedder():
    """Load the embedding model once and reuse it."""
    return SentenceTransformer("all-MiniLM-L6-v2")


def load_pdf(pdf_bytes):
    """Extract text from a PDF held in memory (nothing is written to disk)."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        return "\n".join(page.get_text() for page in doc)


def chunk_text(text, chunk_size=180, overlap=30):
    """Split text into overlapping word chunks.

    The embedding model truncates long inputs, so chunks are kept short.
    """
    words = text.split()
    step = chunk_size - overlap
    return [
        " ".join(words[i:i + chunk_size])
        for i in range(0, len(words), step)
        if i == 0 or i + overlap < len(words)
    ]


def embed(texts):
    """Return unit-length embeddings, so inner product is cosine similarity."""
    return get_embedder().encode(texts, normalize_embeddings=True)


def build_vector_db(embeddings):
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def search(query, index, chunks, top_k=3):
    _, indices = index.search(embed([query]), min(top_k, len(chunks)))
    return [chunks[i] for i in indices[0]]


def build_prompt(question, context_chunks):
    context = "\n\n".join(context_chunks)
    return (
        "Answer the question using only the context below. Be concise. "
        "If the answer is not in the context, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


def ask_llm(question, context_chunks):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "GROQ_API_KEY is not set. Add it to a .env file or to your app secrets."

    client = Groq(api_key=api_key)
    prompt = build_prompt(question, context_chunks)

    for model in LLM_MODELS:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1024,
            )
            return response.choices[0].message.content
        except (NotFoundError, BadRequestError):
            continue  # model unavailable, try the next one

    return "Sorry, could not get an answer. Please try again."
