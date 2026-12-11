
import faiss
import numpy as np


def create_faiss_index(embeddings):

    # Convert embeddings into NumPy array
    vectors = np.array(embeddings, dtype=np.float32)

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(vectors)

    # Get embedding dimensions
    dimension = vectors.shape[1]

    # Create FAISS index
    index = faiss.IndexFlatIP(dimension)

    # Add vectors to index
    index.add(vectors)

    return index


def search_similar_chunks(query_embedding, index, chunks, top_k=3):

    # Convert query into NumPy array
    query_vector = np.array(
        [query_embedding],
        dtype=np.float32
    )

    # Normalize query vector
    faiss.normalize_L2(query_vector)

    # Search for similar chunks
    scores, indices = index.search(
        query_vector,
        min(top_k, index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        results.append({
            "page": chunks[idx]["page"],
            "text": chunks[idx]["text"],
            "score": float(score)
        })

    return results
