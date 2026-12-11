
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
import streamlit as st
# Load API key from .env
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass

if not api_key:
    raise ValueError("GEMINI_API_KEY is not configured.")
# Create Gemini client
client = genai.Client(api_key=api_key)

# Embedding model
MODEL_NAME = "gemini-embedding-001"

def create_embeddings(texts):
    embeddings = []
    batch_size = 50

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        response = client.models.embed_content(
            model=MODEL_NAME,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT"
            )
        )

        for embedding in response.embeddings:
            embeddings.append(embedding.values)

        print(f"Processed {len(embeddings)}/{len(texts)} chunks")

        if i + batch_size < len(texts):
            print("Waiting 60 seconds to respect Gemini's free-tier limit...")
            time.sleep(60)

    return embeddings

def create_query_embedding(question):

    response = client.models.embed_content(
        model=MODEL_NAME,
        contents=question,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY"
        )
    )

    return response.embeddings[0].values
