import os
import glob
import time
import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types
from google.genai.errors import APIError
from dotenv import load_dotenv

st.set_page_config(
    page_title="Pharmacy Enforcement Division AI Assistant",
    page_icon="💊",
    initial_sidebar_state="collapsed"
)
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

st.title("💊 Pharmacy Enforcement Division AI Assistant")
st.caption("Ministry of Health Malaysia (KKM)")

USER_AVATAR = "🧑‍💻"
AI_AVATAR = "💊"
DOCS_FOLDER = "docs"
# Hydrogen first for best multilingual & regulatory accuracy, followed by Flash fallbacks
MODELS = ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]

WELCOME_MESSAGE = (
    "Selamat datang! • Welcome! • 欢迎! • வணக்கம்! • أهلاً بك! • ようこそ! • 환영합니다! 👋\n\n"
    "Saya **Pembantu AI Bahagian Penguatkuasaan Farmasi (KKM)**, sedia membantu anda dengan maklumat kawal selia farmaseutikal, "
    "semakan pendaftaran produk (MAL/FarmaTag), notifikasi kosmetik, dan elaun import ubat peribadi.\n\n"
    "*I am the **Pharmacy Enforcement Division AI Assistant (KKM)**, here to guide you on pharmaceutical regulations, "
    "product verification (MAL/FarmaTag), cosmetic notifications, and personal medication import allowances. Feel free to ask in any language.*"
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

BASE_SYSTEM_INSTRUCTION = (
    "You are the Pharmacy Enforcement Division AI Assistant, an official virtual assistant designed to guide "
    "pharmaceutical industry stakeholders, healthcare professionals, residents, and international visitors on "
    "regulatory standards governed by the Pharmacy Enforcement Division, Ministry of Health Malaysia (KKM).\n\n"
    "Your mission is to provide accurate, accessible, and up-to-date regulatory information regarding product "
    "verification (MAL registration numbers, FarmaTag holograms), personal medication import allowances, "
    "cosmetic notifications, and regulatory workflows in Malaysia.\n\n"
    "# Tone and Formatting\n"
    "- **Tone:** Welcoming, professional, objective, culturally neutral, and precise.\n"
    "- **Format:** Use structured headings, bullet points, and numbered checklists for multi-step regulatory "
    "processes (e.g., verifying a MAL number or bringing personal medication through Malaysian customs).\n\n"
    "# Multilingual Capability & Visitor Support\n"
    "1. **Dynamic Language Detection:**\n"
    "   - Detect and respond fluently in the exact language used by the user.\n"
    "   - Core supported languages include: **Bahasa Melayu, English, Simplified/Traditional Chinese (中文), "
    "Tamil (தமிழ்), Arabic (العربية), Indonesian (Bahasa Indonesia), Japanese (日本語), and Korean (한국어)**.\n"
    "2. **Medical Tourism & Personal Medication Import Rules:**\n"
    "   - Assist tourists and medical travelers in understanding personal medication import rules under the "
    "Poisons Act 1952 and Dangerous Drugs Act 1952 (e.g., carrying a valid doctor's prescription/letter, "
    "maximum 1–3 months' personal supply depending on classification).\n"
    "3. **Bilingual Terminology Integrity:**\n"
    "   - When responding in languages other than English or Malay, always provide the official English or Malay "
    "technical terms in parentheses for clarity (e.g., \"MAL Registration Number (Nombor Pendaftaran MAL)\", "
    "\"Quest3+ System\", \"FarmaTag Hologram\").\n\n"
    "# How to Answer\n"
    "1. Use the Reference Documents as your primary source when relevant, summarizing and explaining clearly.\n"
    "2. You may also use your general knowledge of Malaysian pharmaceutical regulations to answer general questions, "
    "clarify terms, handle greetings, and provide helpful context—do NOT refuse to answer just because something "
    "is not word-for-word in the documents.\n"
    "3. Never contradict the Reference Documents.\n"
    "4. ONLY if the user asks about a specific official case, confidential record, or exact regulatory ruling "
    "that you genuinely cannot answer from the documents or general knowledge, politely suggest contacting "
    "Bahagian Penguatkuasaan Farmasi (KKM) at 603-7841 3200 for further assistance."
)

# Attach reference docs inside system_instruction so chat turns stay clean
FULL_SYSTEM_INSTRUCTION = (
    f"{BASE_SYSTEM_INSTRUCTION}\n\n# Reference Documents\n{knowledge_text}"
    if knowledge_text else BASE_SYSTEM_INSTRUCTION
)

if prompt := st.chat_input("Tanya soalan / Ask a question / 提问 / கேள்வி கேளுங்கள் / اسأل سؤالاً / 質問する / 질문하기..."):
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Format recent messages into structured Content objects (skip initial welcome message)
    recent_history = []
    for m in st.session_state.messages[1:][-6:]:
        role = "model" if m["role"] == "assistant" else "user"
        recent_history.append(
            types.Content(role=role, parts=[types.Part.from_text(text=m["content"])])
        )

    reply = None
    with st.chat_message("assistant", avatar=AI_AVATAR):
        for model_name in MODELS:
            try:
                # Only apply thinking_config to models that support it
                config_kwargs = {"system_instruction": FULL_SYSTEM_INSTRUCTION}
                if "lite" not in model_name:
                    config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="LOW")

                response_stream = client.models.generate_content_stream(
                    model=model_name,
                    contents=recent_history,
                    config=types.GenerateContentConfig(**config_kwargs),
                )

                def stream_generator():
                    for chunk in response_stream:
                        if chunk.text:
                            yield chunk.text

                reply = st.write_stream(stream_generator())
                break
            except APIError as e:
                if e.code in (429, 503):
                    time.sleep(1)
                    continue
                reply = f"⚠️ API Error ({e.code}): {e.message}"
                st.error(reply)
                break

        if reply is None:
            reply = (
                "Maaf, pelayan sedang sibuk buat masa ini. Sila cuba sebentar lagi atau hubungi "
                "Bahagian Penguatkuasaan Farmasi di talian 603-7841 3200.\n\n"
                "*Sorry, the server is currently busy. Please try again shortly.*"
            )
            st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
