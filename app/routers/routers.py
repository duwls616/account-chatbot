from fastapi import APIRouter
from app.agents.agents import run_agent
from typing import List
from app.models import Expenditure
from app.services.embedding_chroma import save_expenditures

router = APIRouter()

@router.post("/chat", summary="어시스턴트와 채팅")
def chat_api(q: str, thread_id: str = "default"):
    """
    챗봇 에이전트에게 메시지를 보냅니다.
    에이전트는 지출 내역을 검색하거나 새로운 지출 내역을 저장할 수 있습니다.
    
    LangGraph의 checkpointer가 thread_id를 기반으로 대화 히스토리를 자동으로 관리합니다.
    
    Args:
        q: 사용자 메시지
        thread_id: 대화 스레드 ID (기본값: "default")
    """
    response = run_agent(q, thread_id=thread_id)
    return {"response": response}

@router.post("/expenditures/embed", summary="지출 내역 임베딩 및 저장")
def embed_expenditures(expenditures: List[Expenditure]):
    """
    지출 기록 목록을 받아 구성된 모델을 사용하여 임베딩하고
    Chroma 벡터 저장소에 저장합니다.
    """
    save_expenditures(expenditures)
    return {"message": f"Successfully saved and embedded {len(expenditures)} expenditure(s)."}
