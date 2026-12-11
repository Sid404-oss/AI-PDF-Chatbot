
from pdf_reader import extract_text_from_pdf

# Open a sample PDF
with open("sample.pdf", "rb") as file:
    pdf_bytes = file.read()

# Extract text
pages = extract_text_from_pdf(pdf_bytes)

# Display results
print("Total pages:", len(pages))

for page in pages:
    print("\nPage:", page["page"])
    print(page["text"][:500])
