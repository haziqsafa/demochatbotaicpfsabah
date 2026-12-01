import os
import glob
import streamlit as st
from google import genai
from google.genai import types
from dotenv import load_dotenv

st.set_page_config(page_title="My AI Chatbot", page_icon="🤖", initial_sidebar_state="collapsed")
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

st.title("My AI Chatbot")

USER_AVATAR = "🧑‍💻"
AI_AVATAR = "🤖"
DOCS_FOLDER = "docs"

WELCOME_MESSAGE = (
    "Selamat datang! • Welcome! • 欢迎! • வணக்கம்! 👋\n\n"
    "Saya sedia membantu menjawab soalan anda. Anda boleh bertanya dalam mana-mana bahasa.\n\n"
    "*I am here to help answer your questions. Feel free to ask in any language.*"
)

@st.cache_resource(ttl=3600 * 24)
def load_knowledge_base():
    uploaded_files = []
    if not os.path.exists(DOCS_FOLDER):
        os.makedirs(DOCS_FOLDER)
        return uploaded_files

    file_paths = glob.glob(os.path.join(DOCS_FOLDER, "*.pdf")) + \
                 glob.glob(os.path.join(DOCS_FOLDER, "*.txt"))

    for path in file_paths:
        gemini_file = client.files.upload(file=path)
        uploaded_files.append(gemini_file)
    return uploaded_files

with st.spinner("Loading knowledge base..."):
    knowledge_files = load_knowledge_base()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": WELCOME_MESSAGE}
    ]

for message in st.session_state.messages:
    avatar = USER_AVATAR if message["role"] == "user" else AI_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

if prompt := st.chat_input("Tanya soalan / Ask a question / 提问 / கேள்வி கேளுங்கள்..."):
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Include recent chat history so follow-up questions work naturally
    chat_history = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}"
        for m in st.session_state.messages[-6:]
    )
    contents = knowledge_files + [chat_history] if knowledge_files else chat_history

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=0.5,
            system_instruction=(
                "You are a friendly, helpful multilingual assistant. Detect the exact language used by the visitor "
                "and ALWAYS respond in that same language (e.g., Bahasa Melayu, English, Mandarin, Tamil, etc.).\n\n"
                "How to answer:\n"
                "1. Use the provided documents as your primary reference when relevant, summarizing and explaining clearly.\n"
                "2. You may also use your general knowledge to answer general questions, clarify terms, handle greetings, "
                "and provide helpful context—do NOT refuse to answer just because something is not word-for-word in the documents.\n"
                "3. Never contradict the provided documents.\n"
                "4. ONLY if the user asks about a specific official case, confidential record, or exact regulatory ruling "
                "that you genuinely cannot answer from the documents or general knowledge, politely suggest contacting "
                "Bahagian Penguatkuasaan Farmasi at 603-7841 3200 for further assistance."
            )
        )
    )

    with st.chat_message("assistant", avatar=AI_AVATAR):
        st.markdown(response.text)
    st.session_state.messages.append({"role": "assistant", "content": response.text})
