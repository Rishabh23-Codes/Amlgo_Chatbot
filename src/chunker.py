
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks(documents, chunk_size=300, chunk_overlap=50):
    try:
        print("Starting chunk creation...")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size ,
            chunk_overlap=chunk_overlap,
            separators=["\n\n","\n",". ","? ","! "," "]
        )

        chunks = splitter.split_documents(documents)

        print(f"Created {len(chunks)} chunks")

        return chunks

    except Exception as e:
        print(f"[ERROR][chunker.py] create_chunks(): {e}")
    