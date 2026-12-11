
from pdf_reader import extract_text_from_pdf
from chunking import create_chunks
from embeddings import create_embeddings

# Read PDF
with open("sample.pdf", "rb") as file:
    pdf_bytes = file.read()

pages = extract_text_from_pdf(pdf_bytes)

# Create chunks
chunks = create_chunks(pages)

# Get chunk texts
texts = [chunk["text"] for chunk in chunks]

# Generate embeddings
embeddings = create_embeddings(texts)

# Display results
print("Total chunks:", len(chunks))
print("Total embeddings:", len(embeddings))

print("Embedding dimensions:", len(embeddings[0]))

print("First 5 values:")
print(embeddings[0][:5])
