
import os
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from google.genai import types
import chromadb


# Load API key
load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


# Step 1: Extract text from PDF
def extract_text(pdf_path):

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# Step 2: Split text into chunks
def split_text(text, chunk_size=500, overlap=100):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# Step 3: Generate embeddings
def generate_embeddings(chunks):

    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=chunks,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT"
        )
    )

    embeddings = []

    for item in response.embeddings:
        embeddings.append(item.values)

    return embeddings


# Step 4: Store embeddings in ChromaDB
def store_in_chromadb(chunks, embeddings):

    chroma_client = chromadb.PersistentClient(
        path="./chroma_db"
    )

    collection = chroma_client.get_or_create_collection(
        name="my_documents"
    )

    ids = []

    for i in range(len(chunks)):
        ids.append(f"chunk_{i}")

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings
    )



# Step 5: Search relevant chunks
def search_documents(question):

    chroma_client = chromadb.PersistentClient(
        path="./chroma_db"
    )

    collection = chroma_client.get_collection(
        name="my_documents"
    )

    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=question,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY"
        )
    )

    query_embedding = response.embeddings[0].values

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    return results["documents"][0]


# Step 6: Classify user question
def classify_question(question):

    prompt = f"""
    Classify the user's question into one of these
    two categories:

    GENERAL:
    Questions about general knowledge, programming,
    science, technology, geography, history,
    public information, etc.

    COMPANY:
    Questions about the specific company's policies,
    employees, salary, leave, work-from-home,
    projects, internal processes, benefits,
    or business information.

    If the user asks about "our company",
    classify it as COMPANY.

    Return ONLY one word:
    GENERAL or COMPANY.

    Question: {question}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    category = response.text.strip().upper()

    if category.startswith("GENERAL"):
        return "GENERAL"

    return "COMPANY"


# Step 7: Generate answer using Gemini
def generate_answer(question, context="", category="GENERAL"):

    # General knowledge question
    if category == "GENERAL":

        prompt = f"""
        You are a helpful AI assistant.

        Answer the following question using your
        general knowledge.

        Question:
        {question}

        Answer:
        """

    # Company-specific question
    else:

        prompt = f"""
        You are an intelligent company assistant.

        Answer the user's question using ONLY the
        company document context provided below.

        If the required information is not available
        in the context, respond:

        "Sorry, this information is not available
        in the company documents."

        Never invent company-specific information.

        Context:
        {context}

        Question:
        {question}

        Answer:
        """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text



if __name__ == "__main__":

    # Company PDF
    pdf_path = "documents/sample.pdf"

    # Extract PDF text
    text = extract_text(pdf_path)

    # Split text into chunks
    chunks = split_text(text)

    # Generate embeddings
    embeddings = generate_embeddings(chunks)

    # Store embeddings
    store_in_chromadb(chunks, embeddings)

    print("\n========== RAG Chatbot Started ==========")
    print("Ask your questions. Type 'exit' to stop.\n")

    # Keep asking questions
    while True:

        question = input("You: ")

        # Exit condition
        if question.lower().strip() == "exit":
            break

        # Classify question
        category = classify_question(question)

        context = ""

        # Retrieve documents only for company questions
        if category == "COMPANY":

            results = search_documents(question)

            context = "\n\n".join(results)

        # Generate answer
        answer = generate_answer(
            question,
            context,
            category
        )

        print("\nAssistant:", answer)
        print("\n" + "=" * 50 + "\n")