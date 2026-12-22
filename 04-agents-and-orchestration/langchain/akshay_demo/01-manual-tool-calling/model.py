"""Approach 1 (Manual Tool Calling) — LLM initialization and manual tool binding."""

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
# Or swap to Google Cloud Vertex AI (1-line change):
# from langchain_google_vertexai import ChatVertexAI

from tools import menu_tool, stock_tool

load_dotenv()

model = ChatOpenAI(model="gpt-4.1-mini")
# model = ChatVertexAI(model="gemini-2.5-flash", location="us-central1")

model_with_tools = model.bind_tools([menu_tool, stock_tool])
