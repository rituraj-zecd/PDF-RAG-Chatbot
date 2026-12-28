
from google import genai
from config import get_api_key

client = genai.Client(api_key=get_api_key())

# Use a vision-capable Gemini model
IMAGE_MODEL = "gemini-3.5-flash-lite"


def analyze_image(image, question):

    prompt = f"""
    You are an NCERT educational assistant.

    Analyze the uploaded image carefully.
    It may contain a textbook diagram, graph, map,
    scientific experiment, equation or table.

    Answer the student's question based on the image.
    Explain the important labels and details.
    If something is not readable, mention that clearly.

    Student's question: {question}
    """

    response = client.models.generate_content(
        model=IMAGE_MODEL,
        contents=[image, prompt]
    )

    return response.text
