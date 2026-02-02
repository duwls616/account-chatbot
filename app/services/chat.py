from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()

model = init_chat_model("gpt-5-nano")

def chat_invoke(q:str):
    response = model.invoke(q)
    return response.content