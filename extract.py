
import pymupdf


def extract_pdf(pdf_path):
    """
    Extract text from a PDF page by page.

    Returns a list containing page number and extracted text.
    """

    extracted_pages = []

    pdf_document = pymupdf.open(pdf_path)

    try:
        total_pages = len(pdf_document)

        print(f"Processing PDF: {pdf_path}")
        print(f"Total pages: {total_pages}")

        for page_index in range(total_pages):

            page = pdf_document.load_page(page_index)

            # Extract text from the current page
            page_text = page.get_text("text")

            extracted_pages.append({
                "page_number": page_index + 1,
                "text": page_text.strip()
            })

        return extracted_pages

    finally:
        pdf_document.close()
