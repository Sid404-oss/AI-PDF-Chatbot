# AI PDF Chatbot

An AI-powered PDF chatbot that allows users to upload PDF documents and ask questions about their content using Retrieval-Augmented Generation (RAG).

## Features

- Upload PDF documents.
- Extract text from PDFs using PyMuPDF.
- Extract text from scanned PDFs using OCR (Tesseract).
- Split extracted text into smaller chunks with page metadata.
- Generate embeddings using Google's Gemini API.
- Retrieve relevant information using FAISS vector search.
- Generate context-based answers using Gemini.
- Display answers with source page references.
- Maintain multiple questions in a chat session.

## Tech Stack

- **Language:** Python
- **Frontend:** Streamlit
- **LLM:** Google Gemini
- **Embeddings:** Gemini Embedding API
- **Vector Database:** FAISS
- **PDF Processing:** PyMuPDF
- **OCR:** Tesseract
- **Libraries:** NumPy, Pillow, python-dotenv

## How It Works

1. User uploads a PDF.
2. Text is extracted from the PDF.
3. Extracted text is divided into overlapping chunks.
4. Gemini converts the chunks into numerical embeddings.
5. FAISS stores and searches the embeddings.
6. The user's question is converted into an embedding.
7. FAISS retrieves the most relevant chunks.
8. Gemini generates an answer using the retrieved context.

## Project Structure

```text
AI-PDF-Chatbot/
│
├── app.py
├── pdf_reader.py
├── chunking.py
├── embeddings.py
├── vector_store.py
├── chatbot.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Sid404-oss/AI-PDF-Chatbot.git
cd AI-PDF-Chatbot
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create a `.env` file in the project folder:

```env
GEMINI_API_KEY=your_api_key_here
```

Never upload your actual API key to GitHub.

### 5. Install Tesseract OCR

Install Tesseract OCR and configure its executable path in `pdf_reader.py` for your operating system.

### 6. Run the application

```bash
streamlit run app.py
```

## Future Improvements

- Improve retrieval accuracy.
- Add conversation memory.
- Support multiple PDF documents.
- Improve error handling and user experience.
- Deploy the application online.

## Author

**Sidharth Manoj**

GitHub: [Sid404-oss](https://github.com/Sid404-oss)