from pathlib import Path
import shutil

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR/"chroma_db"

PDF_FILES=[
    DATA_DIR/"debt.pdf",
    DATA_DIR/"credit.pdf"
]

#check your pdf files 
for pdf in PDF_FILES:
    if not pdf.exists():
        raise FileNotFoundError(
            f"PDF NOT FOUND : {pdf}"
        )

documents = []
for pdf in PDF_FILES:
    print(f"Loading : {pdf.name}")
    loader = PyPDFLoader(str(pdf))
    pages = loader.load()
    documents.extend(pages)
    print(f"Loaded { len(pages)} pages")

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200,
    add_start_index = True
)

chunks = splitter.split_documents(documents)
print(f"Total chunks created: {len(chunks)}")

embeddings = GoogleGenerativeAIEmbeddings(
    model = "models/gemini-embedding-001"
)

if CHROMA_DIR.exists():
    shutil.rmtree(CHROMA_DIR)
    print("OLd vector database removed")

db = Chroma.from_documents(
    documents=chunks,
    embedding = embeddings,
    collection_name = "financial_documents",
    persist_directory = str(CHROMA_DIR)
)

print("================================")
print("PDF INGESTION COMPLETED")
print(f"Total documents: {len(documents)}")
print(f"Total chunks: {len(chunks)}")
print("Chroma database created successfully.")
print("================================")