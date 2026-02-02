from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from pathlib import Path
from langchain_chroma import Chroma
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore

def get_embedding():
    base_embedding = OpenAIEmbeddings(model="text-embedding-3-small")

    store = LocalFileStore("./cache/")

    #캐시선언
    cached_embedding = CacheBackedEmbeddings.from_bytes_store(
        base_embedding,
        store,
        namespace = base_embedding.model
    )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200
    )

    #파일읽어 쪼개기
    BASE_DIR = Path(__file__).resolve().parent.parent
    doc_path = BASE_DIR / 'tax.docx'
    loader = Docx2txtLoader(doc_path)
    document_list = loader.load_and_split(text_splitter=text_splitter)

#     vectorstore = InMemoryVectorStore.from_documents(
#         document_list,
#         cached_embedder
#     )
    #쪼갠 파일을 임베딩하여 chroma에 저장
    database = Chroma.from_documents(
        documents=document_list,
        embedding=cached_embedding,
        collection_name='chroma-tax',
        persist_directory="./chroma"
    )

    return "ok"