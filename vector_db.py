
from qdrant_client import QdrantClient, models
from config import QDRANT_DIR


# Initialize Qdrant database
client = QdrantClient(path=str(QDRANT_DIR))


def get_collection_name(session_id):
    """
    Generate a unique collection name for each session.
    """
    safe_session_id = session_id.replace("-", "_")
    return f"session_{safe_session_id}"


def create_collection(collection_name, vector_size):

    if client.collection_exists(collection_name):
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE
        )
    )

    print(f"Qdrant collection created: {collection_name}")


def store_chunks(chunks, embeddings, session_id):

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings count do not match.")

    if not chunks:
        return

    collection_name = get_collection_name(session_id)

    vector_size = len(embeddings[0])

    create_collection(collection_name, vector_size)

    points = []

    for chunk, embedding in zip(chunks, embeddings):

        point_id = (
            f'{chunk["document_id"]}_'
            f'{chunk["chunk_index"]}'
        )

        import uuid

        point_id = str(
            uuid.uuid5(uuid.NAMESPACE_DNS, point_id)
        )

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
        collection_name=collection_name,
        points=points,
        wait=True
    )

    print(f"{len(points)} chunks stored successfully!")


def search_chunks(query_embedding, session_id, limit=5):

    collection_name = get_collection_name(session_id)

    if not client.collection_exists(collection_name):
        return []

    results = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=limit,
        with_payload=True
    )

    return results.points


def delete_document_chunks(document_id, session_id):

    collection_name = get_collection_name(session_id)

    if not client.collection_exists(collection_name):
        return

    client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(
                            value=document_id
                        )
                    )
                ]
            )
        ),
        wait=True
    )

    print(f"Chunks deleted for document: {document_id}")

def delete_session_collection(session_id):
    collection_name = get_collection_name(session_id)

    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
        print(f"Session collection deleted: {collection_name}")