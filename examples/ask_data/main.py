#from langchain.document_loaders import YoutubeLoader
from src.utils import *
import openai
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

# Import vector store stuff
from langchain.agents.agent_toolkits import (
    create_vectorstore_agent,
    VectorStoreToolkit,
    VectorStoreInfo
)
import textwrap
import pickle
import time 
from datetime import datetime
import os
from dotenv import load_dotenv

from fastapi import FastAPI, FastAPI, File, UploadFile, Security, HTTPException, status
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel
from pathlib import Path
import json

# Load environment variables from a .env file
load_dotenv()

# needs to be revised
api_keys = [os.getenv("api_key_1")]
api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)

def get_api_key(api_key_header: str = Security(api_key_header)) -> str:
    if api_key_header in api_keys:
        return api_key_header
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API Key",
        )

# Now you can safely access the environment variable
#os.environ['OPENAI_API_KEY'] = os.getenv('OPENAI_API_KEY')




# Initialize FastAPI app
app = FastAPI()

# Define request model for API
class QuestionRequest(BaseModel):
    question: str

# Path to your JSON database
json_file_path = Path(__file__).parent / 'data_preprocessed/json/NKB_question_analysis_extended_single_segment_v3.json'

# Load the database
embeddings = OpenAIEmbeddings()
db = create_db_from_json(json_file_path, embeddings)

@app.post("/ask")
async def ask_question(request: QuestionRequest, api_key: str = Security(get_api_key)):
    # Extract question from request
    question = request.question
    
    # Get response from the database
    response, docs = get_response_from_query(db, question)

    sequence = [doc.to_json()['kwargs']['metadata']['seq_num'] for doc in docs]

    # Log question and response
    log_question_and_response(question, response, sequence)

    # # Log documents for performance tracking
    # log_documents(docs)

    return {"response": response}

def log_question_and_response(question, response, sequence):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open("questions_and_responses.txt", "a") as file:
        file.write(f"Timestamp: {timestamp}\n")
        file.write(f"Question: {question}\n")
        file.write(f"Response: {response}\n")
        file.write(f"Docs sequence: {sequence}")
        file.write("\n")
a = 1 
# need to update the port ,usesless comment
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)