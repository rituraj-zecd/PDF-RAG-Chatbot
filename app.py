
import streamlit as st
import pymupdf
import hashlib
import shutil
import uuid
import re

from pathlib import Path

from config import get_session_documents_dir
from ingestion import ingest_pdf
from answer import generate_answer
from image_handler import analyze_image
from vector_db import delete_document_chunks, delete_session_collection


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Your AI Assistant",
    page_icon="📚",
    layout="wide"
)


# --------------------------------------------------
# SESSION MANAGEMENT
# --------------------------------------------------

if "session_id" not in st.query_params:
    st.query_params["session_id"] = str(uuid.uuid4())

session_id = st.query_params["session_id"]

session_documents_dir = get_session_documents_dir(session_id)


if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pending_delete" not in st.session_state:
    st.session_state.pending_delete = None

if "confirm_clear_session" not in st.session_state:
    st.session_state.confirm_clear_session = False

# Image uploader version
if "image_uploader_version" not in st.session_state:
    st.session_state.image_uploader_version = 0


# --------------------------------------------------
# PDF HELPER FUNCTIONS
# --------------------------------------------------

def get_pdf_info(pdf_path):
    """Get basic information about a PDF."""

    try:
        pdf_document = pymupdf.open(pdf_path)

        info = {
            "pages": len(pdf_document),
            "size": round(pdf_path.stat().st_size / 1024, 2)
        }

        pdf_document.close()

        return info

    except Exception:
        return {
            "pages": 0,
            "size": 0
        }


def save_uploaded_files(uploaded_files):
    """Save uploaded PDFs inside the current session folder."""

    saved_files = []

    for uploaded_file in uploaded_files:

        file_bytes = uploaded_file.getvalue()

        file_hash = hashlib.sha256(file_bytes).hexdigest()

        safe_name = re.sub(
            r"[^a-zA-Z0-9._-]",
            "_",
            uploaded_file.name
        )

        file_name = f"{file_hash[:12]}_{safe_name}"

        file_path = session_documents_dir / file_name

        if file_path.exists():
            continue

        with open(file_path, "wb") as file:
            file.write(file_bytes)

        saved_files.append(file_path)

    return saved_files


def delete_pdf(pdf_path):
    """Delete a PDF and its corresponding Qdrant chunks."""

    document_id = f"doc_{pdf_path.stem}"

    delete_document_chunks(
        document_id=document_id,
        session_id=session_id
    )

    if pdf_path.exists():
        pdf_path.unlink()


# --------------------------------------------------
# CLEAR SESSION
# --------------------------------------------------

def clear_current_session():
    """Remove current session's documents, embeddings and chat."""

    delete_session_collection(session_id)

    if session_documents_dir.exists():
        shutil.rmtree(session_documents_dir)

    session_documents_dir.mkdir(parents=True, exist_ok=True)

    st.session_state.chat_history = []
    st.session_state.pending_delete = None
    st.session_state.confirm_clear_session = False

    st.success("Your session has been cleared!")


# --------------------------------------------------
# APPLICATION UI
# --------------------------------------------------

st.title("📚 Your AI Assistant")

st.write(
    "Upload your PDF documents, process them, "
    "and ask questions using AI."
)


# --------------------------------------------------
# PDF UPLOAD
# --------------------------------------------------

st.header("1. Upload PDF Documents")

uploaded_files = st.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True,
    key="pdf_uploader"
)


if uploaded_files:

    if st.button("Add PDFs to Documents"):

        try:
            saved_files = save_uploaded_files(uploaded_files)

            if saved_files:
                st.success(
                    f"{len(saved_files)} PDF(s) uploaded successfully!"
                )
            else:
                st.info("These PDFs are already uploaded.")

            st.rerun()

        except Exception as e:
            st.error(f"Error uploading PDFs: {e}")


# --------------------------------------------------
# DISPLAY UPLOADED PDFS
# --------------------------------------------------

st.header("2. Uploaded Documents")

pdf_files = sorted(session_documents_dir.glob("*.pdf"))

if pdf_files:

    for pdf_path in pdf_files:

        info = get_pdf_info(pdf_path)

        col1, col2, col3 = st.columns([5, 2, 1])

        with col1:
            st.write(f"📄 **{pdf_path.name}**")

        with col2:
            st.caption(
                f"{info['pages']} pages | {info['size']} KB"
            )

        with col3:

            if st.button(
                "Delete",
                key=f"delete_{pdf_path.name}"
            ):
                st.session_state.pending_delete = pdf_path.name

        if st.session_state.pending_delete == pdf_path.name:

            st.warning(
                f"Are you sure you want to delete {pdf_path.name}?"
            )

            confirm_col, cancel_col = st.columns(2)

            with confirm_col:
                if st.button(
                    "Confirm Delete",
                    key=f"confirm_{pdf_path.name}"
                ):

                    try:
                        delete_pdf(pdf_path)

                        st.session_state.pending_delete = None

                        st.success("PDF deleted successfully!")
                        st.rerun()

                    except Exception as e:
                        st.error(f"Error deleting PDF: {e}")

            with cancel_col:
                if st.button(
                    "Cancel",
                    key=f"cancel_{pdf_path.name}"
                ):
                    st.session_state.pending_delete = None
                    st.rerun()

else:
    st.info("No PDFs uploaded yet.")


# --------------------------------------------------
# PROCESS PDFs
# --------------------------------------------------

st.header("3. Process Documents")

if pdf_files:

    if st.button("Process All PDFs"):

        progress_bar = st.progress(0)

        status_text = st.empty()

        successful = 0
        failed = 0

        for index, pdf_path in enumerate(pdf_files):

            status_text.write(
                f"Processing: {pdf_path.name}"
            )

            try:

                ingest_pdf(
                    pdf_path=pdf_path,
                    session_id=session_id
                )

                successful += 1

            except Exception as e:

                failed += 1

                st.error(
                    f"Error processing {pdf_path.name}: {e}"
                )

            progress_bar.progress(
                (index + 1) / len(pdf_files)
            )

        status_text.empty()

        if successful:
            st.success(
                f"{successful} PDF(s) processed successfully!"
            )

        if failed:
            st.warning(
                f"{failed} PDF(s) could not be processed."
            )


# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------

st.header("4. Chat with Your Documents")

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            st.caption(
                f"Source: {message.get('source', 'Unknown')}"
            )

            citations = message.get("citations", [])

            if citations:

                with st.expander("View Sources"):

                    for citation in citations:

                        document_name = citation.get(
                            "document_name",
                            citation.get("document", "Document")
                        )

                        page_number = citation.get(
                            "page_number",
                            citation.get("page", "?")
                        )

                        st.write(
                            f"📄 {document_name} — Page {page_number}"
                        )


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

uploaded_image = st.file_uploader(
    "Upload an image (optional)",
    type=["png", "jpg", "jpeg"],
    key=f"chat_image_{st.session_state.image_uploader_version}"
)


# --------------------------------------------------
# CHAT INPUT
# --------------------------------------------------

question = st.chat_input("Ask your question...")


if question:

    st.session_state.chat_history.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Track whether the image was successfully processed
    reset_image_uploader = False

    with st.chat_message("assistant"):

        with st.spinner("Generating answer..."):

            try:

                if uploaded_image:

                    image_bytes = uploaded_image.getvalue()
                    mime_type = uploaded_image.type

                    answer = analyze_image(
                        image_bytes=image_bytes,
                        mime_type=mime_type,
                        question=question
                    )

                    result = {
                        "answer": answer,
                        "source": "Uploaded Image + Gemini",
                        "citations": []
                    }

                else:

                    result = generate_answer(
                        question=question,
                        session_id=session_id
                    )

                st.markdown(result["answer"])

                st.caption(
                    f"Source: {result.get('source', 'Unknown')}"
                )

                citations = result.get("citations", [])

                if citations:

                    with st.expander("View Sources"):

                        for citation in citations:

                            document_name = citation.get(
                                "document_name",
                                "Document"
                            )

                            page_number = citation.get(
                                "page_number",
                                "?"
                            )

                            st.write(
                                f"📄 {document_name} — Page {page_number}"
                            )

                # Save assistant response
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "source": result.get("source", "Unknown"),
                    "citations": citations
                })

                # Reset image only after successful image processing
                if uploaded_image:
                    reset_image_uploader = True

            except Exception as e:

                error_message = f"Something went wrong: {e}"

                st.error(error_message)

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": error_message,
                    "source": "Error",
                    "citations": []
                })

    # Create a fresh, empty image uploader
    if reset_image_uploader:
        st.session_state.image_uploader_version += 1
        st.rerun()


# --------------------------------------------------
# CLEAR CHAT
# --------------------------------------------------

if st.session_state.chat_history:

    if st.button("Clear Chat History"):

        st.session_state.chat_history = []

        st.rerun()


# --------------------------------------------------
# CLEAR ENTIRE SESSION
# --------------------------------------------------

st.divider()

st.header("Clear Session")

st.write(
    "This will delete your uploaded PDFs, their embeddings, "
    "and your chat history."
)

if not st.session_state.confirm_clear_session:

    if st.button("Clear Entire Session"):

        st.session_state.confirm_clear_session = True
        st.rerun()

else:

    st.warning(
        "Are you sure? This action cannot be undone."
    )

    confirm_col, cancel_col = st.columns(2)

    with confirm_col:

        if st.button("Yes, Clear Everything"):

            try:
                clear_current_session()
                st.rerun()

            except Exception as e:
                st.error(f"Error clearing session: {e}")

    with cancel_col:

        if st.button("Cancel Clear"):

            st.session_state.confirm_clear_session = False
            st.rerun()
