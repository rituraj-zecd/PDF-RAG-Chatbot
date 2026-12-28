
from qdrant_client import QdrantClient, models
from config import QDRANT_DIR


# Initialize local Qdrant database
client = QdrantClient(path=str(QDRANT_DIR))

COLLECTION_NAME = "ncert_documents"


def create_collection(vector_size):
    """
    Create Qdrant collection if it doesn't exist.
    """

    if client.collection_exists(COLLECTION_NAME):
        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE
        )
    )

    print("Qdrant collection created successfully!")


def store_chunks(chunks, embeddings):
    """
    Store text chunks and their embeddings in Qdrant.
    """

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings count do not match.")

    if not chunks:
        return

    vector_size = len(embeddings[0])

    create_collection(vector_size)

    points = []

    for chunk, embedding in zip(chunks, embeddings):

        point_id = (
            f'{chunk["document_id"]}_'
            f'{chunk["chunk_index"]}'
        )

        # Qdrant point IDs must be UUIDs or unsigned integers.
        import uuid
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, point_id))

        points.append(
            models.PointStruct(
                id=point_id,
                vector=embedding,
                payload={
                    "text": chunk["text"],
                    "document_id": chunk["document_id"],
                    "document_name": chunk["document_name"],
                    "page_number": chunk["page_number"],
                    "chunk_index": chunk["chunk_index"],
                    "subject": chunk.get("subject", ""),
                    "class_name": chunk.get("class_name", ""),
                    "chapter": chunk.get("chapter", "")
                }
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True
    )

    print(f"{len(points)} chunks stored successfully in Qdrant!")


def search_chunks(query_embedding, limit=5):
    """
    Search for relevant chunks using a query embedding.
    """

    if not client.collection_exists(COLLECTION_NAME):
        return []

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=limit,
        with_payload=True
    )

    return results.points

def delete_document_chunks(document_id):
    """
    Delete only the Qdrant chunks belonging to one PDF.
    """

    if not client.collection_exists(COLLECTION_NAME):
        return

    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id)
                    )
                ]
            )
        ),
        wait=True
    )

    print(f"Chunks deleted for document: {document_id}")