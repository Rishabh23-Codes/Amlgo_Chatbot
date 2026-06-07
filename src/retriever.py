
def get_retriever(vectordb):
    try:
        print("Creating retriever...")

        retriever = vectordb.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )

        print("Retriever created")

        return retriever

    except Exception as e:
        print(f"[ERROR][retriever.py] get_retriever(): {e}")
