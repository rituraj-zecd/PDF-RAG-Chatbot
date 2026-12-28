
import hashlib
from pathlib import Path

from extract import extract_pdf
from chunking import create_chunks
from embeddings import generate_embeddings
from vector_db import store_chunks
from cleaning import clean_text

from checkpoint import (
    initialize_database,
    register_document,
    update_document_status,
    register_batch,
    update_batch_status,
    get_pending_batches
)


# Number of chunks sent to Gemini in one request
BATCH_SIZE = 8


def calculate_file_hash(file_path):
    """
    Generate SHA256 hash without loading the
    entire PDF into memory.
    """

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


def ingest_pdf(
    pdf_path,
    subject="",
    class_name="",
    chapter=""
):
    """
    Complete PDF ingestion pipeline.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    print(f"\nStarting ingestion: {pdf_path.name}")

    # Step 1: Initialize SQLite
    initialize_database()

    # Step 2: Generate document ID
    file_hash = calculate_file_hash(pdf_path)

    document_id = f"doc_{file_hash}"

    # Step 3: Extract PDF text
    pages = extract_pdf(pdf_path)
    
    # Clean extracted text page by page
    for page in pages:
        page["text"] = clean_text(page["text"])

    total_pages = len(pages)

    print(f"Total pages extracted: {total_pages}")

    # Step 4: Create chunks
    chunks = create_chunks(pages)

    print(f"Total chunks created: {len(chunks)}")

    # Step 5: Add document metadata to chunks
    for chunk in chunks:

        chunk["document_id"] = document_id
        chunk["document_name"] = pdf_path.name
        chunk["subject"] = subject
        chunk["class_name"] = class_name
        chunk["chapter"] = chapter

    # Step 6: Register document in SQLite
    register_document(
        document_id=document_id,
        document_name=pdf_path.name,
        file_path=str(pdf_path.resolve()),
        file_hash=file_hash,
        total_pages=total_pages
    )

    if not chunks:
        update_document_status(document_id, "completed")
        print("No text chunks found in this PDF.")
        return document_id

    # Step 7: Divide chunks into batches
    total_batches = (
        len(chunks) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for batch_number in range(total_batches):
        register_batch(document_id, batch_number)

    # Step 8: Find unfinished batches
    pending_batches = get_pending_batches(document_id)

    update_document_status(document_id, "processing")

    # Step 9: Process unfinished batches
    try:

        for batch_number in pending_batches:

            start = batch_number * BATCH_SIZE
            end = start + BATCH_SIZE

            current_batch = chunks[start:end]

            print(
                f"\nProcessing batch "
                f"{batch_number + 1}/{total_batches}"
            )

            try:
                
                # Generate Gemini embeddings
                texts = [
                    chunk["text"]
                    for chunk in current_batch
                ]

                embeddings = generate_embeddings(texts)

                # Store vectors and metadata in Qdrant
                store_chunks(
                    current_batch,
                    embeddings
                )

                # Mark batch completed only after Qdrant succeeds
                update_batch_status(
                    document_id=document_id,
                    batch_number=batch_number,
                    status="completed",
                    completed_chunks=len(current_batch)
                )

                print(
                    f"Batch {batch_number + 1} completed!"
                )

            except Exception as error:

                update_batch_status(
                    document_id=document_id,
                    batch_number=batch_number,
                    status="failed",
                    error=str(error)
                )

                raise

        # Step 10: Mark document completed
        update_document_status(
            document_id,
            "completed"
        )

        print("\nPDF ingestion completed successfully!")

        return document_id

    except Exception as error:

        update_document_status(
            document_id,
            "failed",
            str(error)
        )

        print(f"\nIngestion failed: {error}")

        raise
