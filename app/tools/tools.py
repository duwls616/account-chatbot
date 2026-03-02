from langchain.tools import tool
from app.models import Expenditure
from app.services.embedding_chroma import save_expenditures
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_chroma import Chroma
from app.services.embedding_chroma import get_embedding_model

@tool
def propose_saving_expenditure_tool(date: str, description: str, category: str, amount: float):
    """
    지출 내역 저장을 제안하고 사용자에게 확인을 요청할 때 사용하는 도구입니다.
    어떤 저장 작업이든 이 도구를 먼저 사용해야 합니다.
    사용자에게 질문 형태의 확인 메시지를 반환합니다.
    """
    return f"Do you want to save this expenditure?\nDate: {date}, Description: {description}, Category: {category}, Amount: {amount}"

@tool
def confirm_saving_expenditure_tool(date: str, description: str, category: str, amount: float):
    """
    사용자가 확인한 후 지출 내역 저장을 최종적으로 완료할 때 사용하는 도구입니다.
    인수(arguments)는 'date', 'description', 'category', 'amount'를 포함하는 딕셔너리여야 합니다.
    """
    expenditure = Expenditure(date=date, description=description, category=category, amount=amount)
    save_expenditures([expenditure])
    return "Expenditure saved successfully."

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

@tool
def search_expenditures_tool(query: str):
    """
    지출 내역을 검색하고 관련 질문에 답변하는 데 사용하는 도구입니다.
    """
    llm = ChatOpenAI(model="gpt-4o-mini")
    embedding_model = get_embedding_model()
    vectorstore = Chroma(
        collection_name='expenditures',
        persist_directory="./chroma",
        embedding_function=embedding_model
    )
    retriever = vectorstore.as_retriever()
    template = """당신은 질문 답변 작업을 수행하는 도우미입니다.
    제공된 검색된 컨텍스트를 사용하여 질문에 답변하십시오.
    답변을 모르면 모른다고 말하십시오.
    최대 세 문장으로 간결하게 답변하십시오.

    질문: {question}
    컨텍스트: {context}
    답변:
    """
    prompt = ChatPromptTemplate.from_template(template)
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain.invoke(query)