"""
Local sentence-transformers embeddings (implements neo4j_graphrag's Embedder).

Used for S-BERT similarity in entity resolution and relation canonicalization.
"""

from neo4j_graphrag.embeddings import Embedder


class LocalEmbeddings(Embedder):
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(text).tolist()

    async def embed_query_async(self, text: str) -> list[float]:
        return self.embed_query(text)  # S-BERT has no async

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts).tolist()
