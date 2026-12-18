
# AI Financial Support Assistant

An AI-powered financial assistant that answers
questions related to debt and credit using
Retrieval-Augmented Generation (RAG).

## Features
- PDF document loading
- Text chunking
- Google Gemini embeddings
- ChromaDB vector storage
- Semantic document retrieval
- Gemini-powered responses
- Debt-to-Income (DTI) calculator
- General mathematical calculator
- AI-based tool routing
- Streamlit chat interface

## Technologies Used
- Python
- Streamlit
- LangChain
- Google Gemini 2.5 Flash
- Gemini Embeddings
- ChromaDB

## Project Structure

financial_assistant/
- app.py
- rag.py
- ingest.py
- requirements.txt
- README.md
- data/
- chroma_db/

## Installation

1. Clone the repository.
2. Install dependencies:

   pip install -r requirements.txt

3. Set your GEMINI_API_KEY environment variable.
4. Run the application:

   streamlit run app.py
