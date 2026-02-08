from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from app.tools.tools import propose_saving_expenditure_tool, confirm_saving_expenditure_tool, search_expenditures_tool
from langchain_core.messages import AIMessage, HumanMessage

def create_chatbot_agent():
    tools = [propose_saving_expenditure_tool, confirm_saving_expenditure_tool, search_expenditures_tool]
    system_prompt = """당신은 유용한 비서입니다.
지출 내역을 저장하고 검색하는 도구 모음에 접근할 수 있습니다.
사용자가 지출 내역을 저장하려고 할 때, 다음 두 단계 프로세스를 따라야 합니다:
1.  먼저, `propose_saving_expenditure_tool`을 사용하여 사용자의 요청을 분석하고 저장될 내용을 사용자에게 보여줍니다. 이 도구는 확인 질문을 반환합니다. 이 질문을 사용자에게 직접 출력해야 합니다.
2.  사용자가 세부 정보를 확인(예: "예", "확인", "알겠습니다" 등으로)하면, 그때 정확히 동일한 세부 정보로 `confirm_saving_expenditure_tool`을 사용하여 저장 프로세스를 완료해야 합니다.
어떠한 세부 정보도 가정하지 마십시오. 저장에 필요한 정보가 누락된 경우 사용자에게 요청하십시오.
"""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0) # Changed from gpt-5-nano
    agent_executor = create_agent(llm, tools, system_prompt)
    return agent_executor

def run_agent(user_input: str, chat_history: list):
    agent_executor = create_chatbot_agent()
    
    # Convert the simple list of messages into the format create_agent expects
    messages = []
    for msg in chat_history:
        if isinstance(msg, HumanMessage):
            messages.append(("user", msg.content))
        elif isinstance(msg, AIMessage):
            messages.append(("assistant", msg.content))
    
    # Add the new user input
    messages.append(("user", user_input))

    result = agent_executor.invoke({
        "messages": messages
    })
    
    # The output from create_agent is a list of messages, we want the last one.
    return result["messages"][-1].content
