import traceback
print("1️⃣ Starting file...")
from fastapi import FastAPI, HTTPException, Header
print("2️⃣ FastAPI imported")
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from fastapi import Form
from fastapi.responses import PlainTextResponse
#from twilio.twiml.messaging_response import MessagingResponse
#from fastapi.responses import Response
from twilio.rest import Client

from passlib.context import CryptContext

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# TWILIO CLIENT

ACCOUNT_SID =""

AUTH_TOKEN = ""

twilio_client = Client(
    ACCOUNT_SID,
    AUTH_TOKEN
)

auth_engine = create_engine("mysql+pymysql://root:@localhost:3306/office_auth_detail")

def hash_password(password):
    return pwd_context.hash(password)

def verify_password(plain, hashed):
    return pwd_context.verify(plain, hashed)

#  LOGIN MODEL
class LoginRequest(BaseModel):
    username: str
    password: str

from rag3 import ask_question, handle_flow, get_user_session
from auth import create_token, verify_token

app = FastAPI()
print("3️⃣ App created")

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Default route → login page
@app.get("/")
def serve_login():
    return FileResponse("static/login.html")

# Chat page route
@app.get("/chat")
def serve_chat():
    return FileResponse("static/index.html")

# Request body model
from typing import Optional

class ChatRequest(BaseModel):
    message: str
    history: list = []
    session_id: Optional[str] = None   

def format_history(history):
    context = ""
    for chat in history[-3:]:
        context += f"User: {chat['user']}\nBot: {chat['bot']}\n"
    return context

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

#  HOME API
@app.get("/")
def home():
    return {"message": "AI Chatbot API running"}

#  LOGIN API (SEPARATE — VERY IMPORTANT)
@app.post("/login")
def login(data: LoginRequest):

    with auth_engine.connect() as conn:

        user = conn.execute(
            text("SELECT * FROM users WHERE username=:u"),
            {"u": data.username}
        ).fetchone()

    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    stored_password = user[2]   # password column
    role = user[3]

    if not verify_password(data.password, stored_password):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = create_token({
        "username": data.username,
        "role": role
    })

    return {"access_token": token}

class SignupRequest(BaseModel):
    username: str
    password: str


@app.post("/signup")
def signup(data: SignupRequest):

    with auth_engine.begin() as conn:

        # check if user exists
        result = conn.execute(
            text("SELECT * FROM users WHERE username=:u"),
            {"u": data.username}
        ).fetchone()

        if result:
            raise HTTPException(status_code=400, detail="User already exists")

        hashed = hash_password(data.password)

        role = "admin" if data.username == "admin" else "user"

        conn.execute(
            text("""
                INSERT INTO users (username, password, role)
                VALUES (:u, :p, :r)
            """),
            {"u": data.username, "p": hashed, "r": role}
        )

    return {"message": "User created successfully"}

#  CHAT API
@app.post("/chat")
async def chat(request: ChatRequest, authorization: str = Header(None)):
    try:
        print("SESSION ID RECEIVED:", request.session_id)
        if not authorization:
            raise HTTPException(status_code=401, detail="Token missing")

        token = authorization.replace("Bearer ", "")
        payload = verify_token(token)

        if not payload:
            raise HTTPException(status_code=401, detail="Invalid token")

        role = payload.get("role", "user")
        
        # session_id = request.session_id

        # GET SESSION
        session_id = request.session_id or "default_session"
        session = get_user_session(session_id)

        user_state = session.get("user_state", {})
        chat_history = session.get("chat_history", [])

        #  CALL WITH SESSION STATE
        response = handle_flow(
            request.message,
            role=role,
            user_state=user_state,
            chat_history=chat_history,
            channel="whatsapp"
        )

        if isinstance(response, dict):
            return {
                "text": response.get("text", ""),
                "options": response.get("options", [])
            }

        return {"text": str(response)}

    except Exception as e:
        print("FULL ERROR TRACE 👇")
        traceback.print_exc()   #  THIS LINE ADDED
        return {"text": f"Error: {str(e)}"}
    
    
import re

def clean_whatsapp_text(text):

    if not text:
        return "No response"

    # REMOVE HTML TAGS
    text = re.sub(r'<.*?>', '', text)

    # CONVERT MARKDOWN LINKS
    # [Google](https://google.com)
    # TO:
    # Google - https://google.com

    text = re.sub(
        r'\[([^\]]+)\]\(([^)]+)\)',
        r'\1 - \2',
        text
    )

    # FIX BREAKS
    text = text.replace("<br>", "\n")

    # REMOVE EXTRA BLANK LINES
    text = re.sub(r'\n\s*\n+', '\n\n', text)

    # LIMIT LENGTH
    text = text[:2000]

    return text.strip()

@app.post("/whatsapp")
async def whatsapp_reply(
    Body: str = Form(...),
    From: str = Form(...)
):

    try:

        print("WHATSAPP MESSAGE:", Body)
        print("FROM:", From)

        
        # USER MESSAGE
        user_message = Body

        # PHONE NUMBER AS SESSION
        session_id = From

        # GET USER SESSION
        session = get_user_session(session_id)

        user_state = session.get("user_state", {})
        chat_history = session.get("chat_history", [])

        # CALL YOUR EXISTING CHATBOT
        response = handle_flow(
            user_message,
            role="user",
            user_state=user_state,
            chat_history=chat_history,
            channel="whatsapp"
        )
        
        print("WHATSAPP RESPONSE TYPE:", type(response))
        print("WHATSAPP RESPONSE:", response)

        # HANDLE RESPONSE FORMAT
        if isinstance(response, dict):

            bot_reply = response.get("text", "")

            # REPORT DOWNLOAD LINK
            if response.get("download_url"):

                bot_reply += (
                    "\n\n📥 Download Report:\n"
                    + "https://suffocate-gratified-collar.ngrok-free.dev"
                    + response["download_url"]
                )

            # ADD OPTIONS TO WHATSAPP
            if response.get("options"):

                bot_reply += "\n\n"

                navigation_commands = ["BACK", "MENU", "ASK", "EXIT"]

                for i, option in enumerate(response["options"], start=1):

                    # Skip navigation commands
                    if option in navigation_commands:
                        continue

                    bot_reply += f"{i}. {option}\n"

        else:
            bot_reply = str(response)

        # CLEAN WHATSAPP TEXT
        bot_reply = clean_whatsapp_text(bot_reply)

        # SEND MESSAGE USING TWILIO REST API
        twilio_client.messages.create(
            from_='whatsapp:+14155238886',
            body=bot_reply[:1580],
            to=From
        )

        print("WHATSAPP MESSAGE SENT")

        return {
            "status": "sent"
        }

    except Exception as e:

        print("WHATSAPP ERROR:", e)

        return {
            "status": "error",
            "message": str(e)
        }
    
from fastapi.responses import FileResponse
import os

from fastapi import Depends

@app.get("/download-report")
def download_report(file: str):

    file_path = os.path.join("reports", file)

    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(
        path=file_path,
        filename=file,
        media_type="text/csv"
    )
    
# C:\Users\Dell\anaconda3\python.exe -m uvicorn main3:app --reload --port 8001

# python -m uvicorn main3:app --host 0.0.0.0 --port 8001


# reload server : netstat -ano | findstr :8001           PS C:\Users\Dell\Desktop\AI try2\Backend> netstat -ano | findstr :8001
#  TCP    0.0.0.0:8001           0.0.0.0:0              LISTENING       8552
#PS C:\Users\Dell\Desktop\AI try2\Backend> taskkill /PID 85542 /F
#ERROR: The process "85542" not found.
#PS C:\Users\Dell\Desktop\AI try2\Backend> taskkill /PID 8552 /F 
#SUCCESS: The process with PID 8552 has been terminated.



#whatsapp :   python -m uvicorn main3:app --reload --port 8000

#ngroq: .\ngrok.exe http 8000

#nroq path: cd C:\Users\Dell\Downloads\ngrok-v3-stable-windows-amd64
# then run: .\ngrok.exe http 8000
# add /whatsapp after url 