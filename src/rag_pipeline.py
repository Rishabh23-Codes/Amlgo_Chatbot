from src.retriever import get_retriever
from src.reranker import rerank
from src.generator import get_llm, prompt


class RAGPipeline:

    def __init__(self, vectordb):
        try:
            print("Initializing RAG Pipeline")

            self.retriever = get_retriever(vectordb)
            self.llm = get_llm()

            print("RAG Pipeline Ready")

        except Exception as e:
            print(f"[ERROR] RAG init failed: {e}")

    def query(self, question):

        print(f"\nQUESTION: {question}")

        docs = self.retriever.invoke(question)
        print(f"Retrieved docs: {len(docs)}")

        docs = rerank(question, docs)
        print("Reranking complete")

        context = "\n\n".join(
            [d.page_content for d in docs]
        )

        print(f"Context length: {len(context)}")

        formatted_prompt = prompt.invoke({
            "context": context,
            "question": question
        })

        print("Sending request to Groq")
        print("#############################")

        response = self.llm.stream(formatted_prompt)

        return response, docs