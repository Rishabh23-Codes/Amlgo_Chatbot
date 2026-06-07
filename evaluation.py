
import numpy as np

from src.document_loader import load_document
from src.chunker import create_chunks
from src.embedder import get_embedding_model
from src.vector_store import create_vector_store
from src.rag_pipeline import RAGPipeline


class RAGEvaluator:

    def __init__(self, pdf_path):
        self.pdf_path = pdf_path
        self.embeddings = get_embedding_model()

    def build_rag(self, chunk_size):

        print(f"\n[INFO] Testing chunk size: {chunk_size}")

        docs = load_document(self.pdf_path)

        chunks = create_chunks(
            docs,
            chunk_size=chunk_size,
            chunk_overlap=int(chunk_size * 0.2)
        )

        vectordb = create_vector_store(
            chunks,
            self.embeddings
        )

        rag = RAGPipeline(vectordb)

        return rag

    def run_query(self, rag, question):

        response_stream, docs = rag.query(question)

        answer_parts = []

        for chunk in response_stream:

            if hasattr(chunk, "content"):
                answer_parts.append(
                    chunk.content
                )
            else:
                answer_parts.append(
                    str(chunk)
                )

        answer = "".join(answer_parts)

        return answer, docs


    def retrieval_score(
        self,
        docs,
        expected_keywords
    ):

        combined_text = " ".join(
            [d.page_content.lower() for d in docs]
        )

        found = 0

        for keyword in expected_keywords:

            if keyword.lower() in combined_text:
                found += 1

        return found / len(expected_keywords)


    def answer_score(
        self,
        answer,
        expected_keywords
    ):

        answer = answer.lower()

        found = 0

        for keyword in expected_keywords:

            if keyword.lower() in answer:
                found += 1

        return found / len(expected_keywords)

 
    def combined_score(
        self,
        retrieval,
        answer
    ):

        return (
            retrieval * 0.7
            +
            answer * 0.3
        )


    def evaluate(
        self,
        chunk_sizes,
        test_cases
    ):

        final_results = []

        for size in chunk_sizes:

            rag = self.build_rag(size)

            all_scores = []

            print("\n" + "=" * 80)
            print(f"CHUNK SIZE = {size}")
            print("=" * 80)

            for case in test_cases:

                question = case["question"]

                expected_keywords = case[
                    "expected_keywords"
                ]

                answer, docs = self.run_query(rag,question)
                retrieval = self.retrieval_score(docs,expected_keywords)
                answer_sc = self.answer_score(answer,expected_keywords)
                total = self.combined_score(retrieval,answer_sc)
                all_scores.append(total)

                print(f"\nQUESTION: {question}")

                print(
                    f"Retrieval Score: "
                    f"{retrieval:.2f}"
                )

                print(
                    f"Answer Score: "
                    f"{answer_sc:.2f}"
                )

                print(
                    f"Combined Score: "
                    f"{total:.2f}"
                )

            avg_score = np.mean(all_scores)

            final_results.append(
                {
                    "chunk_size": size,
                    "score": avg_score
                }
            )

        self.show_results(final_results)

        return final_results


    def show_results(self,results):

        print("\n")
        print("=" * 80)
        print("FINAL RESULTS")
        print("=" * 80)

        best_size = None
        best_score = -1

        for row in results:

            print(
                f"Chunk Size: "
                f"{row['chunk_size']}"
                f" | Score: "
                f"{row['score']:.3f}"
            )

            if row["score"] > best_score:

                best_score = row["score"]
                best_size = row[
                    "chunk_size"
                ]

        print("\n")
        print(
            f"BEST CHUNK SIZE: "
            f"{best_size}"
        )

        print(
            f"BEST SCORE: "
            f"{best_score:.3f}"
        )



if __name__ == "__main__":

    evaluator = RAGEvaluator(
        pdf_path="data/AI Training Document.pdf"
    )

    chunk_sizes = [100,150,200,250,300]

    test_cases = [

        {
            "question":
            "what are fees and taxes",

            "expected_keywords":
            [
                "fees",
                "taxes",
                "seller",
                "services"
            ]
        },

        {
            "question":
            "when can an account be suspended",

            "expected_keywords":
            [
                "suspend",
                "account",
                "policy",
                "violation"
            ]
        },

        {
            "question":
            "what are seller responsibilities",

            "expected_keywords":
            [
                "seller",
                "fees",
                "delivery",
                "payment"
            ]
        },

        {
            "question":
            "what happens if policies are violated",

            "expected_keywords":
            [
                "suspend",
                "restrict",
                "limit",
                "account"
            ]
        }

    ]

    evaluator.evaluate(
        chunk_sizes,
        test_cases
    )