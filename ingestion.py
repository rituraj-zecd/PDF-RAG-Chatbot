
from pathlib import Path

from extract import extract_pdf
from chunking import create_chunks
from embeddings import generate_embeddings
from vector_db import store_chunks
from cleaning import clean_text


# Number of chunks sent to Gemini in one request
BATCH_SIZE = 8


def ingest_pdf(
    pdf_path,
    session_id,
    subject="",
    class_name="",
    chapter=""
):
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    print(f"\nStarting ingestion: {pdf_path.name}")

    # Step 1: Extract PDF text
    pages = extract_pdf(pdf_path)

    # Step 2: Clean extracted text
    for page in pages:
        page["text"] = clean_text(page["text"])

    total_pages = len(pages)
    print(f"Total pages extracted: {total_pages}")

    # Step 3: Create chunks
    chunks = create_chunks(pages)

    print(f"Total chunks created: {len(chunks)}")

    # Step 4: Add document metadata
    document_id = f"doc_{pdf_path.stem}"

    for chunk in chunks:
        chunk["document_id"] = document_id
        chunk["document_name"] = pdf_path.name
        chunk["subject"] = subject
        chunk["class_name"] = class_name
        chunk["chapter"] = chapter

    if not chunks:
        print("No text chunks found in this PDF.")
        return document_id

    # Step 5: Process chunks in batches
    total_batches = (
        len(chunks) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for batch_number in range(total_batches):

        start = batch_number * BATCH_SIZE
        end = start + BATCH_SIZE

        current_batch = chunks[start:end]

        print(
            f"\nProcessing batch "
            f"{batch_number + 1}/{total_batches}"
        )

        texts = [
            chunk["text"]
            for chunk in current_batch
        ]

        # Generate embeddings
        embeddings = generate_embeddings(texts)

        # Store embeddings in the current user's collection
        store_chunks(
            chunks=current_batch,
            embeddings=embeddings,
            session_id=session_id
        )

        print(
            f"Batch {batch_number + 1} completed!"
        )

    print("\nPDF ingestion completed successfully!")

    return document_id
