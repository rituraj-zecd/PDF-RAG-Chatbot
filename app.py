
import streamlit as st
import pymupdf
import hashlib
import os
from pathlib import Path

from config import DOCUMENTS_DIR
from ingestion import ingest_pdf
from answer import generate_answer
from image_handler import analyze_image
from vector_db import delete_document_chunks
from checkpoint import delete_document_records


# --------------------------------
# Configuration
# --------------------------------

st.set_page_config(
    page_title="Your AI Assistant",
    page_icon="📚",
    layout="wide"
)

DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------
# Session State
# --------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pending_delete" not in st.session_state:
    st.session_state.pending_delete = None


# --------------------------------
# Helper: Get PDF Information
# --------------------------------

def get_pdf_info(pdf_path):

    try:
        with pymupdf.open(pdf_path) as pdf:
            page_count = len(pdf)

        file_size = os.path.getsize(pdf_path) / (1024 * 1024)

        return page_count, file_size

    except Exception:
        return 0, 0


# --------------------------------
# Helper: Calculate PDF Hash
# --------------------------------

def calculate_file_hash(pdf_path):

    sha256 = hashlib.sha256()

    with open(pdf_path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(block)

    return sha256.hexdigest()


# --------------------------------
# Helper: Save Uploaded PDFs
# --------------------------------

def save_uploaded_files(uploaded_files):

    saved_count = 0

    for uploaded_file in uploaded_files:

        file_bytes = uploaded_file.getvalue()

        file_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        existing_files = list(
            DOCUMENTS_DIR.glob(
                f"{file_hash[:12]}_*.pdf"
            )
        )

        if existing_files:

            st.info(
                f"{uploaded_file.name} is already uploaded."
            )

            continue

        safe_name = Path(uploaded_file.name).name

        final_name = f"{file_hash[:12]}_{safe_name}"

        save_path = DOCUMENTS_DIR / final_name

        with open(save_path, "wb") as file:
            file.write(file_bytes)

        saved_count += 1

    return saved_count


# --------------------------------
# Helper: Delete PDF
# --------------------------------

def delete_pdf(pdf_path):

    # Calculate the same hash used during ingestion
    file_hash = calculate_file_hash(pdf_path)

    # Use the document ID format from ingestion.py
    document_id = f"doc_{file_hash}"

    # Delete Qdrant chunks
    delete_document_chunks(document_id)

    # Delete SQLite checkpoint records
    delete_document_records(document_id)

    # Delete original PDF
    pdf_path.unlink()


# --------------------------------
# UI: Header
# --------------------------------

st.title("📚AI Assistant")

st.write(
    "Upload PDFs and ask questions "
    "using your documents or general knowledge."
)

st.divider()


# --------------------------------
# UI: PDF Upload
# --------------------------------

st.subheader("1. Upload PDF Documents")

uploaded_files = st.file_uploader(
    "Select one or multiple PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    st.write("### Selected files")

    for uploaded_file in uploaded_files:

        file_size = uploaded_file.size / (1024 * 1024)

        st.write(
            f"📄 {uploaded_file.name} - "
            f"{file_size:.2f} MB"
        )

    if st.button(
        "Add PDFs to Documents",
        type="primary"
    ):

        try:

            saved_count = save_uploaded_files(
                uploaded_files
            )

            if saved_count:

                st.success(
                    f"{saved_count} PDF(s) saved successfully!"
                )

            st.rerun()

        except Exception as error:

            st.error(f"Upload failed: {error}")


st.divider()


# --------------------------------
# UI: Uploaded Documents
# --------------------------------

st.subheader("2. Uploaded Documents")

pdf_files = sorted(
    DOCUMENTS_DIR.glob("*.pdf")
)

if not pdf_files:

    st.info("No PDF documents uploaded yet.")

else:

    total_pages = 0
    total_size = 0

    st.write(f"Total documents: {len(pdf_files)}")

    # Display each PDF with its own Delete button
    for pdf_path in pdf_files:

        page_count, file_size = get_pdf_info(pdf_path)

        total_pages += page_count
        total_size += file_size

        col1, col2, col3 = st.columns([5, 2, 1])

        with col1:

            st.write(f"📄 **{pdf_path.name}**")

        with col2:

            st.write(
                f"{page_count} pages | {file_size:.2f} MB"
            )

        with col3:

            if st.button(
                "Delete",
                key=f"delete_{pdf_path.name}"
            ):

                st.session_state.pending_delete = str(pdf_path)

                st.rerun()

        # Confirmation section
        if st.session_state.pending_delete == str(pdf_path):

            st.warning(
                f"Are you sure you want to delete "
                f"{pdf_path.name}?"
            )

            confirm_col, cancel_col = st.columns(2)

            with confirm_col:

                if st.button(
                    "Yes, Delete",
                    key=f"confirm_{pdf_path.name}",
                    type="primary"
                ):

                    try:

                        delete_pdf(pdf_path)

                        st.session_state.pending_delete = None

                        st.success(
                            f"{pdf_path.name} deleted successfully!"
                        )

                        st.rerun()

                    except Exception as error:

                        st.error(
                            f"Unable to delete PDF: {error}"
                        )

            with cancel_col:

                if st.button(
                    "Cancel",
                    key=f"cancel_{pdf_path.name}"
                ):

                    st.session_state.pending_delete = None

                    st.rerun()

    # Document statistics
    col1, col2, col3 = st.columns(3)

    col1.metric("Total PDFs", len(pdf_files))
    col2.metric("Total Pages", total_pages)
    col3.metric("Total Size", f"{total_size:.2f} MB")

    st.divider()


    # --------------------------------
    # UI: Ingestion
    # --------------------------------

    st.subheader("3. Process PDF Documents")

    st.write(
        "Click below to extract text, create chunks, "
        "generate embeddings and store them in Qdrant."
    )

    if st.button(
        "Process All PDFs",
        type="primary"
    ):

        progress_bar = st.progress(0)

        success_count = 0
        failed_count = 0

        for index, pdf_path in enumerate(pdf_files):

            st.write(
                f"Processing: **{pdf_path.name}**"
            )

            try:

                ingest_pdf(
                    pdf_path=pdf_path
                )

                success_count += 1

                st.success(
                    f"{pdf_path.name} processed successfully!"
                )

            except Exception as error:

                failed_count += 1

                st.error(
                    f"Failed to process {pdf_path.name}: {error}"
                )

            progress_bar.progress(
                (index + 1) / len(pdf_files)
            )

        st.write("---")

        st.write(
            f"Successfully processed: {success_count}"
        )

        st.write(
            f"Failed documents: {failed_count}"
        )


st.divider()


# --------------------------------
# UI: Chat Section
# --------------------------------

st.subheader("4. Ask Your Questions")

st.write(
    "Ask questions about your uploaded textbooks "
    "or other general topics."
)


# --------------------------------
# Display Previous Conversation
# --------------------------------

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):

        st.write(message["content"])

        if message["role"] == "assistant":

            st.caption(
                f"Source: {message['source']}"
            )

            for citation in message["citations"]:

                st.caption(
                    f"📄 {citation['document']} "
                    f"- Page {citation['page']}"
                )


# --------------------------------
# New Chat Input with Image Upload
# --------------------------------

col1, col2 = st.columns([5, 1])

with col1:

    question = st.chat_input(
        "Ask something ..."
    )

with col2:

    uploaded_image = st.file_uploader(
        "Image",
        type=["png", "jpg", "jpeg"],
        key="chat_image",
        label_visibility="collapsed"
    )


# --------------------------------
# Process User Question
# --------------------------------

if question:

    with st.chat_message("user"):

        st.write(question)

        if uploaded_image:

            st.image(
                uploaded_image,
                caption="Uploaded image",
                width=350
            )

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                # Image-based question
                if uploaded_image:

                    from PIL import Image

                    image = Image.open(
                        uploaded_image
                    ).convert("RGB")

                    answer = analyze_image(
                        image=image,
                        question=question
                    )

                    result = {
                        "answer": answer,
                        "source": "Uploaded Image + Gemini",
                        "citations": []
                    }

                # Text-based question
                else:

                    result = generate_answer(question)

                # Display answer
                st.write(result["answer"])

                st.caption(
                    f"Source: {result['source']}"
                )

                # Display citations
                for citation in result["citations"]:

                    st.caption(
                        f"📄 {citation['document']} "
                        f"- Page {citation['page']}"
                    )

                # Save conversation
                st.session_state.chat_history.append({
                    "role": "user",
                    "content": question
                })

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "source": result["source"],
                    "citations": result["citations"]
                })

            except Exception as error:

                st.error(
                    f"Unable to generate answer: {error}"
                )
