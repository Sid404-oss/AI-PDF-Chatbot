
from pdf_reader import extract_text_from_pdf
from chunking import create_chunks
from embeddings import create_embeddings, create_query_embedding
from vector_store import create_faiss_index, search_similar_chunks

# 1. Read PDF
with open("sample.pdf", "rb") as file:
    pdf_bytes = file.read()

pages = extract_text_from_pdf(pdf_bytes)

# 2. Create chunks
chunks = create_chunks(pages)

# 3. Generate document embeddings
texts = [chunk["text"] for chunk in chunks]

embeddings = create_embeddings(texts)

# 4. Create FAISS index
index = create_faiss_index(embeddings)

print("FAISS index created!")
print("Total vectors:", index.ntotal)

# 5. Ask a question
question = input("\nAsk a question about your PDF: ")

# 6. Generate question embedding
query_embedding = create_query_embedding(question)

# 7. Find similar chunks
results = search_similar_chunks(
    query_embedding,
    index,
    chunks,
    top_k=3
)

# 8. Display results
print("\nMost relevant PDF content:")

for i, result in enumerate(results):

    print("\nResult:", i + 1)
    print("Page:", result["page"])
    print("Similarity:", round(result["score"], 4))
    print("Text:", result["text"])
