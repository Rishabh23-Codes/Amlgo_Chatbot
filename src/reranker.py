
from sentence_transformers import CrossEncoder


try:
    print("Loading reranker model...")

    reranker = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    print("Reranker loaded")

except Exception as e:
    print(f"[ERROR][reranker.py] Model loading: {e}")



def rerank(query, docs):
    try:
        print(f"Reranking {len(docs)} docs")

        pairs = [(query, doc.page_content) for doc in docs]

        scores = reranker.predict(pairs)

        ranked = sorted(
            zip(scores, docs),
            reverse=True,
            key=lambda x: x[0]
        )

        print("Reranking complete")

        return [doc for score, doc in ranked]

    except Exception as e:
        print(f"[ERROR][reranker.py] rerank(): {e}")
