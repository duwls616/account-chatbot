from typing import List
from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from pathlib import Path
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from pydantic import BaseModel

# Pydantic model for expenditure data
class Expenditure(BaseModel):
    date: str
    description: str
    category: str
    amount: float

def get_embedding_model():
    base_embedding = OpenAIEmbeddings(model="text-embedding-3-small")
    store = LocalFileStore("./cache/")
    return CacheBackedEmbeddings.from_bytes_store(
        base_embedding, store, namespace=base_embedding.model
    )

def save_expenditures(expenditures: List[Expenditure]):
    """
    Saves a list of expenditures to the Chroma database.
    """
    embedding_model = get_embedding_model()
    db = Chroma(
        persist_directory="./chroma",
        embedding_function=embedding_model,
        collection_name="expenditures"
    )

    documents = []
    for exp in expenditures:
        doc = Document(
            page_content=f"Date: {exp.date}, Description: {exp.description}, Category: {exp.category}, Amount: {exp.amount}",
            metadata=exp.model_dump()
        )
        documents.append(doc)

    db.add_documents(documents)
    print(f"Successfully saved {len(documents)} expenditures to ChromaDB.")

