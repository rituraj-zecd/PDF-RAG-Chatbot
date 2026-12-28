
from google import genai
from google.genai import types

from config import get_api_key, EMBEDDING_MODEL
from vector_db import search_chunks


# Initialize Gemini client
client = genai.Client(api_key=get_api_key())


def generate_query_embedding(question):
    """
    Convert student question into an embedding.
    """

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=question,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY"
        )
    )

    return response.embeddings[0].values


def retrieve_context(question, limit=5):
    """
    Retrieve relevant chunks from Qdrant.
    """

    # Step 1: Generate question embedding
    query_embedding = generate_query_embedding(question)

    # Step 2: Search Qdrant
    results = search_chunks(
        query_embedding=query_embedding,
        limit=limit
    )

    retrieved_chunks = []

    # Step 3: Extract text and metadata
    for result in results:

        retrieved_chunks.append({
            "text": result.payload["text"],
            "document_name": result.payload["document_name"],
            "page_number": result.payload["page_number"],
            "subject": result.payload.get("subject", ""),
            "class_name": result.payload.get("class_name", ""),
            "chapter": result.payload.get("chapter", ""),
            "score": result.score
        })

    return retrieved_chunks