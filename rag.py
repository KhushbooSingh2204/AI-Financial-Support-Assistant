
from pathlib import Path

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma


# ------------------------------------------
# 1. PROJECT CONFIGURATION
# ------------------------------------------

BASE_DIR = Path(__file__).parent

CHROMA_DIR = BASE_DIR / "chroma_db"


# ------------------------------------------
# 2. LOAD EXISTING VECTOR DATABASE
# ------------------------------------------

def load_vector_database():

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    db = Chroma(
        collection_name="financial_documents",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    return db


# ------------------------------------------
# 3. CREATE IMPROVED RETRIEVER
# ------------------------------------------

def create_retriever(db):

    retriever = db.as_retriever(
        search_type="mmr",

        search_kwargs={
            "k": 4,
            "fetch_k": 12,
            "lambda_mult": 0.7
        }
    )

    return retriever


# ------------------------------------------
# 4. SEARCH FINANCIAL DOCUMENTS
# ------------------------------------------

def search_financial_documents(question, retriever):

    documents = retriever.invoke(question)

    return documents


# ------------------------------------------
# 5. FORMAT RETRIEVED CONTEXT
# ------------------------------------------

def format_context(documents):

    context_parts = []

    for index, doc in enumerate(documents, start=1):

        source = Path(
            doc.metadata.get("source", "Unknown PDF")
        ).name

        # PyPDFLoader page numbers start from zero
        page = doc.metadata.get("page", 0) + 1

        content = doc.page_content

        formatted_content = f"""
SOURCE {index}

Document: {source}
Page: {page}

Content:
{content}
"""

        context_parts.append(formatted_content)

    return "\n\n".join(context_parts)


# ------------------------------------------
# 6. COMPLETE RAG SEARCH FUNCTION
# ------------------------------------------

def retrieve_financial_information(question, retriever):

    documents = search_financial_documents(
        question,
        retriever
    )

    context = format_context(documents)

    return context, documents
