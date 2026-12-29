
from google import genai
from google.genai import types

from config import get_api_key


client = genai.Client(api_key=get_api_key())

# Vision-capable Gemini model
IMAGE_MODEL = "gemini-3.5-flash-lite"


def analyze_image(image_bytes, mime_type, question):

    prompt = f"""
    You are a helpful assistant.

    Analyze the uploaded image carefully.
    It may contain a textbook diagram, graph, map,
    scientific experiment, equation or table.

    Answer the student's question based on the image.
    Explain the important labels and details.
    If something is not readable, mention that clearly.

    Student's question: {question}
    """

    # Convert image bytes into Gemini-compatible image input
    image_part = types.Part.from_bytes(
        data=image_bytes,
        mime_type=mime_type
    )

    response = client.models.generate_content(
        model=IMAGE_MODEL,
        contents=[image_part, prompt]
    )

    return response.text
