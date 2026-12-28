
# PDF RAG Chatbot

A chatbot that allows users to upload PDF files and ask questions using RAG (Retrieval-Augmented Generation).

## Technologies Used
- Python
- Streamlit
- Google Gemini API
- Qdrant
- SQLite
- PyMuPDF

## Features
- Upload PDF files
- Extract and process PDF text
- Generate embeddings
- Store vectors in Qdrant
- Ask questions about uploaded PDFs
- Get general answers when information is not available in PDFs

## Run Locally

Install dependencies:

    pip install -r requirements.txt

Start the application:

    streamlit run app.py
