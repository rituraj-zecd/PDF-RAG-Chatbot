
def create_chunks(extracted_pages, chunk_size=450, overlap=75):
    """
    Split extracted PDF pages into smaller chunks.

    chunk_size and overlap are measured in words,
    not exact model tokens.
    """

    all_chunks = []
    global_chunk_index = 0

    for page in extracted_pages:

        page_number = page["page_number"]
        text = page["text"]

        if not text.strip():
            continue

        words = text.split()

        if not words:
            continue

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)

            if chunk_text.strip():

                all_chunks.append({
                    "chunk_index": global_chunk_index,
                    "page_number": page_number,
                    "text": chunk_text
                })

                global_chunk_index += 1

            if end >= len(words):
                break

            start = end - overlap

    return all_chunks
