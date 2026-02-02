from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from app.services.chat import chat_invoke
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore

def get_retrieved_answer(q: str):
    base_embedding = OpenAIEmbeddings(model="text-embedding-3-small")
    store = LocalFileStore("./cache/")
    #캐시선언
    cached_embedding = CacheBackedEmbeddings.from_bytes_store(
        base_embedding,
        store,
        namespace = base_embedding.model
    )

    database = Chroma(
        collection_name='chroma-tax',
        persist_directory="./chroma",
        embedding_function=cached_embedding
    )

    #연관데이터 검색
    #ex) query = '연봉 5천만원인 직장인의 소득세는 얼마인가요?'
    retrieved_docs = database.similarity_search(q, k=3)

    prompt =f"""[Identity]
    당신은 소득세법 전문가입니다.
    Context를 참고하여 사용자의 질문에 답해주세요

    [Context]
    {retrieved_docs}
    Question: {q}"""
    answer = chat_invoke(prompt)

    return answer