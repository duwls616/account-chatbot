from fastapi import APIRouter
from app.services.embedding_chroma import get_embedding
from app.services.chat import chat_invoke
from app.services.rag_with_search import get_retrieved_answer

router = APIRouter(prefix="/chat")

@router.get("/")
def chat_api(q: str):
    return chat_invoke(q)

@router.get("/embedding")
def embedding_api():
    return get_embedding()

@router.get("/search")
def search_api(q: str):
    return get_retrieved_answer(q)

