import os
import streamlit as st

import logging
import warnings

# Hide transformers warnings
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# Hide Python warnings
warnings.filterwarnings("ignore")

# Reduce logging noise
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("faiss").setLevel(logging.ERROR)

from src.document_loader import load_document
from src.embedder import get_embedding_model
from src.vector_store import load_vector_store, create_vector_store, save_vector_store
from src.rag_pipeline import RAGPipeline
from src.chunker import create_chunks
from src.config import MODEL


st.set_page_config(page_title="Amlgo Labs RAG Assistant", page_icon="🛡️", layout="wide")



@st.cache_resource
def init_resources():
    embeddings = get_embedding_model()
    db_path = "vectordb/faiss_200"
    pdf_path="data/AI Training Document.pdf"
    
    if not os.path.exists(os.path.join(db_path, "index.faiss")):
        

        docs=load_document(pdf_path)

        if len(docs):
            print(f"Loaded {len(docs)} documents")
        else:
            raise Exception("No documents loaded from PDF.")
        chunks = create_chunks(docs)

        print(f"Created {len(chunks)} chunks")


        os.makedirs(db_path, exist_ok=True)
        vectordb = create_vector_store(chunks,embeddings)
        
        save_vector_store(vectordb, db_path)
    
    # Load the database safely
    vectordb = load_vector_store(db_path, embeddings)
    rag = RAGPipeline(vectordb)
    
    return vectordb, rag

# Initialize everything once
vectordb, rag = init_resources()

st.title("Amlgo RAG Chatbot💬")


with st.sidebar.container(border=True):
    st.markdown("### 🖥️ System Info")
 
    st.markdown(f"**Model:** `{MODEL}`")
    st.markdown(f"**Indexed Chunks:** `{vectordb.index.ntotal}`")

if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()


if "messages" not in st.session_state:
    st.session_state.messages = []


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

        if "sources" in msg:

            for i, src in enumerate(msg["sources"]):

                if isinstance(src, str):
                    with st.expander(f"Chunk {i+1}"):
                        st.write(src)

                elif isinstance(src, dict):
                    filename = os.path.basename(
                        src.get("source", "Unknown")
                    )

                    page = src.get("page", "Unknown")

                    with st.expander(
                        f"📄 {filename} | Page {page}"
                    ):
                        st.write(
                            src.get("content", "")
                        )

query = st.chat_input("Ask a question...")

if query:

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)


    with st.chat_message("assistant"):
        answer_generator, docs = rag.query(query)
        

        full_response = st.write_stream(answer_generator)
        answer_not_found = ("information not found" in full_response.lower())
        
        print("DOCS FOUND:", len(docs))
        sources_to_save = []

        if not answer_not_found and len(docs) > 0:
            
            for i, d in enumerate(docs):
                
                source_info = {
            "source": d.metadata.get("source", "Unknown"),
            "page": d.metadata.get("page", "Unknown"),
            "content": d.page_content
        }

                sources_to_save.append(source_info)


    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": full_response,
            "sources": sources_to_save
        }
    )
    
    st.rerun()
    