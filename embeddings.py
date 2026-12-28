
from google import genai
from google.genai import types
from config import get_api_key, EMBEDDING_MODEL
from tenacity import retry, stop_after_attempt, wait_exponential


# Initialize Gemini client
client = genai.Client(api_key=get_api_key())


@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=30, max=60),
    reraise=True
)
def generate_embeddings(texts):
    """
    Generate embeddings for a list of text chunks.
    """

    if not texts:
        return []

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT"
        )
    )

    embeddings = []

    for item in response.embeddings:
        embeddings.append(item.values)

    return embeddings
