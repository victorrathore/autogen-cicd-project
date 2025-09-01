
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_get_chat_history():
    response = client.get("/api/chat")
    assert response.status_code == 200
    assert isinstance(response.json()["messages"], list)

def test_post_chat_message():
    message = {"message": "Hello, AI!"}
    response = client.post("/api/chat", json=message)
    assert response.status_code == 200
    assert response.json()["status"] == "success"
    assert "bot_response" in response.json()