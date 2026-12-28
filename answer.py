
from google import genai

from config import get_api_key, GENERATION_MODEL
from retrieval import retrieve_context


# Initialize Gemini
client = genai.Client(api_key=get_api_key())


# Initial relevance threshold.
# We will tune this using actual PDF questions.
RELEVANCE_THRESHOLD = 0.55



def generate_answer(question):
    retrieved_chunks = retrieve_context(question, limit=5)

    relevant_chunks = [
        chunk for chunk in retrieved_chunks
        if chunk["score"] >= RELEVANCE_THRESHOLD
    ]

    # Step 1: Try answering from uploaded PDFs
    if relevant_chunks:
        context = ""

        for chunk in relevant_chunks:
            context += f"""
Document: {chunk['document_name']}
Page: {chunk['page_number']}
Content: {chunk['text']}
"""

        prompt = f"""
You are an educational AI assistant.

Answer the user's question using the provided PDF context.

IMPORTANT:
1. Answer naturally and directly, like a teacher explaining a topic.
2. Never use phrases such as "Based on the PDF", "According to the document", or "Provided context".
3. Do not mention PDFs, documents, retrieved chunks, or internal sources.
4. Start directly with the answer.
5. Provide detailed, well-structured explanations.
6. Use simple language, headings, bullet points and examples.
7. Do not invent information.
8. Avoid unnecessary repetition.
9. Always respond in the same language as the user's question.
10. If the user asks in Hindi, answer in Hindi using Devanagari script.
11. If the user asks in English, answer in English.
12. If the user asks in Hinglish, respond in Hinglish.
13. Keep technical terms in English where appropriate.
PDF Context:
{context}

User Question:
{question}

Generate a detailed, well-structured educational answer.
"""
        response = client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt
        )

        textbook_answer = response.text.strip()

        # Step 2: Check whether the answer was found
        if "CONTEXT_NOT_FOUND" not in textbook_answer:
            return {
                "answer": textbook_answer,
                "source": "Uploaded PDFs",
                "citations": [
                    {
                        "document": chunk["document_name"],
                        "page": chunk["page_number"]
                    }
                    for chunk in relevant_chunks
                ]
            }

    # Step 3: General knowledge fallback
    general_prompt = f"""
You are a helpful educational assistant.

The answer was not found in the uploaded textbooks.

Answer the following question using your general knowledge.
Give a clear and accurate answer suitable for students.
1. Always respond in the same language as the user's question.
2. If the user asks in Hindi, answer in Hindi using Devanagari script.
3. If the user asks in English, answer in English.
4. If the user asks in Hinglish, respond in Hinglish.
5. Keep technical terms in English where appropriate.

Question: {question}
"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=general_prompt
    )

    return {
        "answer": response.text,
        "source": "General Gemini Knowledge",
        "citations": []
    }
