from pinecone import Pinecone, ServerlessSpec

class PineconeStore:
    INDEX_NAME = "intermediate-rag"

    def __init__(self, api_key: str, dimension: int):
        self.pc = Pinecone(api_key=api_key)
        existing = [idx["name"] for idx in self.pc.list_indexes()]
        if self.INDEX_NAME not in existing:
            self.pc.create_index(
                name=self.INDEX_NAME,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        self.index = self.pc.Index(self.INDEX_NAME)

    def upsert(self, vectors, namespace: str):
        if vectors:
            self.index.upsert(vectors=vectors, namespace=namespace)

    def query(self, query_vector, top_k, threshold, namespace, metadata_filter=None):
        response = self.index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
            namespace=namespace,
            filter=metadata_filter,
        )
        matches = []
        for match in response.get("matches", []):
            score = float(match.get("score", 0.0))
            if score >= threshold:
                matches.append({
                    "id": match.get("id"),
                    "score": score,
                    "metadata": match.get("metadata", {}),
                })
        return matches
