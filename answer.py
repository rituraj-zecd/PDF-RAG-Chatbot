
from google import genai

from config import get_api_key, GENERATION_MODEL
from retrieval import retrieve_context


# Initialize Gemini
client = genai.Client(api_key=get_api_key())

RELEVANCE_THRESHOLD = 0.55


def generate_answer(question, session_id):

    # Retrieve chunks only from the current user's PDFs
    retrieved_chunks = retrieve_context(
        question,
        session_id=session_id,
        limit=5
    )

    # Filter relevant chunks
    relevant_chunks = [
        chunk for chunk in retrieved_chunks
        if chunk["score"] >= RELEVANCE_THRESHOLD
    ]

    # If relevant PDF content exists
    if relevant_chunks:

        context = ""

        for chunk in relevant_chunks:
            context += f"""
Document: {chunk['document_name']}
Page: {chunk['page_number']}
Content: {chunk['text']}
"""

        prompt = f"""
You are a helpful educational AI assistant.

Answer the user's question using the provided PDF context.

IMPORTANT INSTRUCTIONS:

1. Use the PDF context only when it contains information
   that answers the user's question.
2. If the answer cannot be found in the context,
   respond with exactly: CONTEXT_NOT_FOUND
3. Do not guess or invent information.
4. Answer naturally and directly.
5. Use simple language and examples where appropriate.
6. Avoid unnecessary repetition.
7. Answer in the same language as the user's question.
8. Hindi questions in Devanagari.
9. English questions in English.
10. Hinglish questions in Hinglish.
11. Keep technical terms in English where appropriate.

PDF CONTEXT:
{context}

USER QUESTION:
{question}

Generate the answer.
"""

        response = client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt
        )

        textbook_answer = (response.text or "").strip()

        if (
            textbook_answer
            and "CONTEXT_NOT_FOUND" not in textbook_answer
        ):
            citations = [
                {
                    "document_name": chunk["document_name"],
                    "page_number": chunk["page_number"]
                }
                for chunk in relevant_chunks
            ]

            return {
                "answer": textbook_answer,
                "source": "Uploaded PDFs",
                "citations": citations
            }

    # If PDF context is unavailable or insufficient,
    # answer using Gemini's general knowledge.

    general_prompt = f"""
You are a helpful educational AI assistant.

The answer was not found in the uploaded PDFs.

Answer the following question using your general knowledge.

IMPORTANT:
1. Give a clear and accurate answer.
2. Use simple language and examples where appropriate.
3. Avoid unnecessary repetition.
4. Answer in the same language as the user's question.
5. Hindi questions in Devanagari.
6. English questions in English.
7. Hinglish questions in Hinglish.
8. Keep technical terms in English where appropriate.

USER QUESTION:
{question}
"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=general_prompt
    )

    return {
        "answer": response.text or "Sorry, I could not generate an answer.",
        "source": "General Gemini Knowledge",
        "citations": []
    }
