from fastapi import APIRouter
from app.agents.agents import run_agent
from langchain_core.messages import HumanMessage, AIMessage
from typing import List
from app.services.embedding_chroma import Expenditure, save_expenditures

router = APIRouter()

# In-memory chat history (for demonstration purposes)
chat_history = []

@router.post("/chat", summary="어시스턴트와 채팅")
def chat_api(q: str):
    """
    챗봇 에이전트에게 메시지를 보냅니다.
    에이전트는 지출 내역을 검색하거나 새로운 지출 내역을 저장할 수 있습니다.
    """
    response = run_agent(q, chat_history)
    # todo 사용자별 history 관리
    chat_history.append(HumanMessage(content=q))
    chat_history.append(AIMessage(content=response))
    return {"response": response}

@router.post("/expenditures/embed", summary="지출 내역 임베딩 및 저장")
def embed_expenditures(expenditures: List[Expenditure]):
    """
    지출 기록 목록을 받아 구성된 모델을 사용하여 임베딩하고
    Chroma 벡터 저장소에 저장합니다.
    """
    save_expenditures(expenditures)
    return {"message": f"Successfully saved and embedded {len(expenditures)} expenditure(s)."}
