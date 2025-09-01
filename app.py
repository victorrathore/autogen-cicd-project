from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import asyncio
from autogen_agentchat.agents import AssistantAgent, CodeExecutorAgent, UserProxyAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import TextMentionTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient

app = FastAPI()

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# LLM Config
model_client = OpenAIChatCompletionClient(model="gpt-4o")

# Chat message model
class ChatMessage(BaseModel):
    message: str

# Chat history
chat_history = []

# AutoGen Agents
analyzer = AssistantAgent(
    name="analyzer",
    model_client=model_client,
    system_message="Analyze user messages and suggest responses."
)

responder = AssistantAgent(
    name="responder",
    model_client=model_client,
    system_message="Provide intelligent responses to user messages."
)

user_proxy = UserProxyAgent(name="user_proxy")

# Termination
termination = TextMentionTermination("TERMINATE", sources=["analyzer", "responder"])

# Group Chat
team = RoundRobinGroupChat([user_proxy, analyzer, responder], termination_condition=termination)

@app.get("/api/chat")
async def get_chat_history():
    return {"messages": chat_history}

@app.post("/api/chat")
async def post_chat_message(chat: ChatMessage):
    user_message = chat.message
    chat_history.append({"role": "user", "content": user_message})
    # AutoGen task
    task = f"User message: {user_message}. Analyze and respond intelligently. End with TERMINATE."
    try:
        result = await team.run_stream(task=task)
        bot_response = result[-1]["content"] if result else "🤖 Sorry, something went wrong."
    except Exception as e:
        bot_response = f"Error: {e}"
    chat_history.append({"role": "bot", "content": bot_response})
    return {"status": "success", "bot_response": bot_response}
