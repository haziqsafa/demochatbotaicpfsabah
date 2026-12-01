import os
import glob
import time
import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types
from google.genai.errors import APIError
from dotenv import load_dotenv

st.set_page_config(page_title="My AI Chatbot", page_icon="🤖", initial_sidebar_state="collapsed")
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

st.title("My AI Chatbot")

USER_AVATAR = "🧑‍💻"
AI_AVATAR = "🤖"
DOCS_FOLDER = "docs"
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash"]

WELCOME_MESSAGE = (
    "Selamat datang! • Welcome! • 欢迎! • வணக்கம்! 👋\n\n"
    "Saya sedia membantu menjawab soalan anda. Anda boleh bertanya dalam mana-mana bahasa.\n\n"
    "*I am here to help answer your questions. Feel free to ask in any language.*"
)

@st.cache_resource(ttl=3600 * 24)
def load_knowledge_base():
    if not os.path.exists(DOCS_FOLDER):
        os.makedirs(DOCS_FOLDER)
        return ""

    texts = []
    for path in glob.glob(os.path.join(DOCS_FOLDER, "*.pdf")):
        reader = PdfReader(path)
        pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        texts.append(f"--- Document: {os.path.basename(path)} ---\n{pdf_text}")

    for path in glob.glob(os.path.join(DOCS_FOLDER, "*.txt")):
        with open(path, "r", encoding="utf-8") as f:
            texts.append(f"--- Document: {os.path.basename(path)} ---\n{f.read()}")

    return "\n\n".join(texts)

with st.spinner("Loading knowledge base..."):
    knowledge_text = load_knowledge_base()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": WELCOME_MESSAGE}
    ]

for message in st.session_state.messages:
    avatar = USER_AVATAR if message["role"] == "user" else AI_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

SYSTEM_INSTRUCTION = (
    "You are a friendly, helpful multilingual assistant. Detect the exact language used by the visitor "
    "and ALWAYS respond in that same language (e.g., Bahasa Melayu, English, Mandarin, Tamil, etc.).\n\n"
    "How to answer:\n"
    "1. Use the Reference Documents as your primary reference when relevant, summarizing and explaining clearly.\n"
    "2. You may also use your general knowledge to answer general questions, clarify terms, handle greetings, "
    "and provide helpful context—do NOT refuse to answer just because something is not word-for-word in the documents.\n"
    "3. Never contradict the Reference Documents.\n"
    "4. ONLY if the user asks about a specific official case, confidential record, or exact regulatory ruling "
    "that you genuinely cannot answer from the documents or general knowledge, politely suggest contacting "
    "Bahagian Penguatkuasaan Farmasi at 603-7841 3200 for further assistance."
)

if prompt := st.chat_input("Tanya soalan / Ask a question / 提问 / கேள்வி கேளுங்கள்..."):
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    chat_history = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}"
        for m in st.session_state.messages[-6:]
    )

    full_prompt = (
        f"Reference Documents:\n{knowledge_text}\n\nConversation:\n{chat_history}"
        if knowledge_text else chat_history
    )

    reply = None
    for model_name in MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                    system_instruction=SYSTEM_INSTRUCTION,
                ),
            )
            reply = response.text
            break
        except APIError as e:
            if e.code in (429, 503):
                time.sleep(1)
                continue
            reply = f"⚠️ API Error ({e.code}): {e.message}"
            break

    if reply is None:
        reply = (
            "Maaf, pelayan sedang sibuk buat masa ini. Sila cuba sebentar lagi atau hubungi "
            "Bahagian Penguatkuasaan Farmasi di talian 603-7841 3200.\n\n"
            "*Sorry, the server is currently busy. Please try again shortly.*"
        )

    with st.chat_message("assistant", avatar=AI_AVATAR):
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
