# src/embedder.py
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import os
from typing import List, Dict

# Load the free HuggingFace model (downloads once, cached after)
MODEL_NAME = "all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)

VECTOR_STORE_PATH = "data/vector_store.faiss"
METADATA_STORE_PATH = "data/metadata.pkl"

def embed_texts(texts: List[str]) -> np.ndarray:
    """Convert a list of strings into embedding vectors."""
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    return embeddings

def build_vector_store(chunks: List[Dict]) -> faiss.IndexFlatL2:
    """
    Takes parsed resume chunks, embeds them, stores in FAISS.
    Each chunk is a dict: {"section": "Skills", "content": "...", "source": "resume.pdf"}
    """
    texts = [chunk["content"] for chunk in chunks]
    embeddings = embed_texts(texts)

    # Create FAISS index
    dimension = embeddings.shape[1]  # 384 for MiniLM
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    # Save index to disk
    faiss.write_index(index, VECTOR_STORE_PATH)

    # Save metadata (section names, sources) alongside
    with open(METADATA_STORE_PATH, "wb") as f:
        pickle.dump(chunks, f)

    print(f"Vector store built: {index.ntotal} chunks indexed")
    return index

def load_vector_store():
    """Load existing FAISS index and metadata from disk."""
    if not os.path.exists(VECTOR_STORE_PATH):
        raise FileNotFoundError("Vector store not found. Run build_vector_store first.")

    index = faiss.read_index(VECTOR_STORE_PATH)
    with open(METADATA_STORE_PATH, "rb") as f:
        metadata = pickle.load(f)

    return index, metadata

def search(query: str, top_k: int = 5) -> List[Dict]:
    """
    Given a JD or query string, find the most relevant resume chunks.
    Returns top_k chunks with their similarity scores.
    """
    index, metadata = load_vector_store()

    query_vector = model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_vector, top_k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        chunk = metadata[idx].copy()
        chunk["score"] = round(float(dist), 4)  # lower = more similar in L2
        results.append(chunk)

    return results