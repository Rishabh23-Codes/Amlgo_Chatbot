
from langchain_community.document_loaders import PyPDFLoader,TextLoader

def load_document(file_path):
    try:
        print(f"Loading document: {file_path}")

        if file_path.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        else:
            loader = TextLoader(file_path)

        docs = loader.load()

        print(f"Loaded {len(docs)} pages")

        return docs

    except Exception as e:
        print(f"[ERROR][document_loader.py] load_document(): {e}")
  