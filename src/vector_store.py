
from langchain_community.vectorstores import FAISS

def create_vector_store(chunks, embeddings):
    try:
        print("Creating FAISS vector store...")

        vectordb = FAISS.from_documents(
            documents=chunks,
            embedding=embeddings
        )

        print("FAISS vector store created")

        return vectordb

    except Exception as e:
        print(f"[ERROR][vector_store.py] create_vector_store(): {e}")



def save_vector_store(vectordb, path):
    try:
        print(f"Saving vector store to {path}")

        vectordb.save_local(path)

        print("Vector store saved")

    except Exception as e:
        print(f"[ERROR][vector_store.py] save_vector_store(): {e}")



def load_vector_store(path, embeddings):
    try:
        print(f"Loading vector store from {path}")

        vectordb = FAISS.load_local(
            path,
            embeddings,
            allow_dangerous_deserialization=True
        )

        print("Vector store loaded")

        return vectordb

    except Exception as e:
        print(f"[ERROR][vector_store.py] load_vector_store(): {e}")
