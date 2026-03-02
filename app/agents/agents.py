from typing import TypedDict, Annotated, Sequence
from langchain.agents import create_agent
from app.tools.tools import propose_saving_expenditure_tool, confirm_saving_expenditure_tool, search_expenditures_tool
from langchain_core.messages import AIMessage, HumanMessage, BaseMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langchain.chat_models import init_chat_model
from langgraph.graph.message import add_messages

# 상태 타입 정의
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

# 호출마다 새 MemorySaver()를 만들면 대화가 저장되지 않음. 한 인스턴스를 재사용해야 함.
_checkpointer = MemorySaver()

SYSTEM_PROMPT = """당신은 유용한 비서입니다.
지출 내역을 저장하고 검색하는 도구 모음에 접근할 수 있습니다.
사용자가 지출 내역을 저장하려고 할 때, 다음 두 단계 프로세스를 따라야 합니다:
1.  먼저, `propose_saving_expenditure_tool`을 사용하여 사용자의 요청을 분석하고 저장될 내용을 사용자에게 보여줍니다. 이 도구는 확인 질문을 반환합니다. 이 질문을 사용자에게 직접 출력해야 합니다.
2.  사용자가 세부 정보를 확인(예: "예", "확인", "알겠습니다" 등으로)하면, 그때 정확히 동일한 세부 정보로 `confirm_saving_expenditure_tool`을 사용하여 저장 프로세스를 완료해야 합니다.
어떠한 세부 정보도 가정하지 마십시오. 저장에 필요한 정보가 누락된 경우 사용자에게 요청하십시오.
"""

def create_chatbot_agent():
    """
    LangGraph StateGraph를 사용하여 에이전트 그래프를 생성합니다.
    """
    tools = [propose_saving_expenditure_tool, confirm_saving_expenditure_tool, search_expenditures_tool]
    
    model = init_chat_model("gpt-5-nano")
    
    # LangGraph StateGraph를 사용하여 에이전트 생성
    # create_agent는 내부적으로 StateGraph를 사용하여 에이전트 워크플로우를 구성합니다
    agent = create_agent(
        model,
        tools,
        checkpointer=_checkpointer,
    )

    return agent

def run_agent(user_input: str, thread_id: str = "default"):
    """
    LangGraph 기반 에이전트를 실행합니다.
    
    Args:
        user_input: 사용자 입력 메시지
        thread_id: 대화 스레드 ID (기본값: "default")
    
    Returns:
        에이전트의 응답 메시지
    """
    agent_executor = create_chatbot_agent()
    
    config = {"configurable": {"thread_id": thread_id}}
    
    # 기존 상태 확인하여 시스템 메시지가 있는지 체크
    try:
        state = agent_executor.get_state(config)
        existing_messages = state.values.get("messages", [])
        has_system_message = any(isinstance(msg, SystemMessage) for msg in existing_messages)
    except:
        has_system_message = False
    
    # 메시지 리스트 구성
    messages = []
    
    # 시스템 프롬프트 추가 (첫 메시지인 경우에만)
    # checkpointer가 자동으로 기존 메시지들을 불러오므로 새 메시지만 추가하면 됨
    if not has_system_message:
        messages.append(SystemMessage(content=SYSTEM_PROMPT))
    
    # 새로운 사용자 입력 추가
    # checkpointer가 자동으로 기존 대화 히스토리와 합쳐줌
    messages.append(HumanMessage(content=user_input))

    # 에이전트 실행
    # checkpointer가 thread_id를 기반으로 기존 메시지들을 자동으로 불러와서 합침
    result = agent_executor.invoke(
        {"messages": messages},
        config=config,
    )
    
    # 마지막 메시지 반환
    return result["messages"][-1].content
