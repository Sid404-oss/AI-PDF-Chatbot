
from embeddings import client
from google.genai import types

GENERATION_MODEL = "gemini-3.5-flash-lite"


def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:
        return "I couldn't find this information in the uploaded PDF."

    context = ""

    for i, chunk in enumerate(retrieved_chunks):
        context += f"""
        [Source {i + 1} | Page {chunk['page']}]
        {chunk['text']}
        """

    prompt = f"""
    You are an AI assistant that answers questions using PDF documents.

    Rules:
    1. Answer ONLY using the provided PDF context.
    2. Do not use outside knowledge.
    3. If the answer is not available in the context,
       say "This information is not available in the uploaded PDF."
    4. Mention the relevant page number in your answer.
    5. Explain in simple language.

    PDF CONTEXT:
    {context}

    USER QUESTION:
    {question}

    ANSWER:
    """

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=500
        )
    )

    if not response.text:
        return "Sorry, I couldn't generate an answer."

    return response.text
