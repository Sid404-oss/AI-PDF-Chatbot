
from pdf_reader import extract_text_from_pdf
from chunking import create_chunks

with open("sample.pdf", "rb") as file:
    pdf_bytes = file.read()

pages = extract_text_from_pdf(pdf_bytes)

chunks = create_chunks(pages)

print("Total pages:", len(pages))
print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks[:5]):

    print("\nChunk:", i + 1)
    print("Page:", chunk["page"])
    print("Text:", chunk["text"])
