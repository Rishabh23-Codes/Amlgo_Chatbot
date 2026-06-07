
from langchain_huggingface import HuggingFaceEmbeddings


def get_embedding_model():
    try:
        print("Loading embedding model...")

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        print("Embedding model loaded")

        return embeddings

    except Exception as e:
        print(f"[ERROR][embedder.py] get_embedding_model(): {e}")
