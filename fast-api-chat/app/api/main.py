from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import json
import sys
from pathlib import Path
from typing import List

# Add the repo root to the path so running this file directly can import `insight_bot`.
project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from insight_bot.core.agent import InsightAgentDeps
from insight_bot.tools import (
    data_query,
    survey_finder,
    analysis_planner,
    vector_search,
    web_search,
)
from pydantic_ai import UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage

app = FastAPI()

# Define the path to the static directory relative to this file
static_dir = Path(__file__).parent.parent / "static"

# Serve static files
app.mount("/static", StaticFiles(directory=static_dir), name="static")

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self.deps = InsightAgentDeps()
        self.message_history: List[ModelMessage] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def send_message(self, message: str, websocket: WebSocket):
        await websocket.send_text(message)

    def reset_conversation(self):
        self.deps = InsightAgentDeps()
        self.message_history = []

manager = ConnectionManager()

async def send_welcome_message(websocket: WebSocket):
    """Sends the initial welcome message with survey information."""
    try:
        all_metadata = manager.deps._get_survey_metadata()
        if all_metadata:
            surveys_info = "I have access to the following surveys:\n"
            for name, meta in all_metadata.items():
                summary = meta.get('survey_summary', 'No description available.')
                surveys_info += f"- **{name}**: {summary.strip()}\n"
        else:
            surveys_info = "I don't have access to any surveys at the moment."

        await manager.send_message(json.dumps({
            "type": "bot_message",
            "message": f"Welcome to Survey Insight Assistant.\n\n{surveys_info}\n\nChoose the survey you want to talk about."
        }), websocket)
        
    except Exception as e:
        await manager.send_message(json.dumps({
            "type": "bot_message", 
            "message": f"Welcome to Survey Insight Assistant. Could not load survey information: {e}"
        }), websocket)

@app.get("/")
async def get():
    with open(static_dir / "index.html") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    await send_welcome_message(websocket)
    
    try:
        while True:
            data = await websocket.receive_text()
            message_data = json.loads(data)
            
            if message_data["type"] == "user_message":
                user_message = message_data["message"]
                
                if user_message.lower() == "/new":
                    manager.reset_conversation()
                    await send_welcome_message(websocket)
                    continue
                
                try:
                    # Import tools to ensure they're registered
                    _ = survey_finder
                    _ = data_query
                    _ = analysis_planner
                    _ = vector_search
                    _ = web_search
                    
                    result = await survey_finder.insight_agent.run(
                        user_prompt=user_message,
                        deps=manager.deps,
                        message_history=manager.message_history,
                    )
                    
                    await manager.send_message(json.dumps({
                        "type": "bot_message",
                        "message": result.output
                    }), websocket)
                    
                    # Update message history
                    manager.message_history.extend(result.new_messages())
                    
                except UnexpectedModelBehavior as e:
                    await manager.send_message(json.dumps({
                        "type": "bot_message",
                        "message": "I'm sorry, I encountered an issue and couldn't process your request. Please try again or rephrase your question."
                    }), websocket)
                    
    except WebSocketDisconnect:
        manager.disconnect(websocket)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
