
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from app.routers import routers
from fastapi import FastAPI

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini")

def create_app():
    app = FastAPI()
    app.include_router(routers.router)
    return app

app = create_app()