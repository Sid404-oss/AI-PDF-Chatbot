
from pdf_reader import extract_text_from_pdf
from chunking import create_chunks
from embeddings import create_embeddings, create_query_embedding
from vector_store import create_faiss_index, search_similar_chunks
from chatbot import generate_answer

# 1. Read the PDF
with open("sample.pdf", "rb") as file:
    pdf_bytes = file.read()

pages = extract_text_from_pdf(pdf_bytes)
print("PDF pages extracted:", len(pages))

# 2. Split PDF text into chunks
chunks = create_chunks(pages)
print("Total chunks:", len(chunks))

# 3. Create embeddings
texts = [chunk["text"] for chunk in chunks]
embeddings = create_embeddings(texts)

# 4. Create FAISS index
index = create_faiss_index(embeddings)
print("FAISS index created!")

# 5. Ask a question
question = input("\nAsk a question about your PDF: ")

# 6. Convert question into an embedding
query_embedding = create_query_embedding(question)

# 7. Retrieve relevant chunks
retrieved_chunks = search_similar_chunks(
    query_embedding, index, chunks, top_k=3
)

# 8. Generate the answer
answer = generate_answer(question, retrieved_chunks)

print("\nAI ANSWER:")
print(answer)
