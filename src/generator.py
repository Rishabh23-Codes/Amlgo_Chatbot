
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from src.prompt_template import PROMPT
from src.config import MODEL
from dotenv import load_dotenv


load_dotenv()

try:
    prompt = ChatPromptTemplate.from_template(
        PROMPT
    )
except Exception as e:
    print(f"[ERROR][generator.py] Prompt creation: {e}")



def get_llm():
    try:
        print("Loading Groq LLM...")

        llm = ChatGroq(
            model=MODEL
        )

        print("LLM loaded")

        return llm

    except Exception as e:
        print(f"[ERROR][generator.py] get_llm(): {e}")
