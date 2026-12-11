
import pymupdf
import pytesseract
from PIL import Image
from io import BytesIO

import shutil
import os

tesseract_path = shutil.which("tesseract")

if tesseract_path:
    pytesseract.pytesseract.tesseract_cmd = tesseract_path
elif os.name == "nt":
    pytesseract.pytesseract.tesseract_cmd = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )

def extract_text_from_pdf(pdf_bytes):

    pdf = pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    pages = []

    for page_number, page in enumerate(pdf, start=1):

        # First try normal text extraction
        text = page.get_text().strip()

        # If very little text is found, use OCR
        if len(text) < 200:

            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(2, 2),
                alpha=False
            )

            image = Image.open(
                BytesIO(pix.tobytes("png"))
            )

            text = pytesseract.image_to_string(
                image,
                lang="eng"
            ).strip()

        if text:

            pages.append({
                "page": page_number,
                "text": text
            })

    pdf.close()

    return pages
