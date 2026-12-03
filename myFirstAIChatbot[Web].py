import os
import glob
import time
import numpy as np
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
EMBED_MODEL = "gemini-embedding-001"
MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]

WELCOME_MESSAGE = (
    "Selamat datang! • Welcome! • 欢迎! • வணக்கம்! • أهلاً بك! • ようこそ! • 환영합니다! 👋\n\n"
    "Saya **Pembantu AI Bahagian Penguatkuasaan Farmasi (KKM)**, sedia membantu anda dengan maklumat kawal selia farmaseutikal, "
    "semakan pendaftaran produk (MAL/FarmaTag), notifikasi kosmetik, dan elaun import ubat peribadi.\n\n"
    "*I am the **Pharmacy Enforcement Division AI Assistant (KKM)**, here to guide you on pharmaceutical regulations, "
    "product verification (MAL/FarmaTag), cosmetic notifications, and personal medication import allowances. Feel free to ask in any language.*"
)

def chunk_text(text, chunk_size=1000, overlap=150):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]

@st.cache_resource(ttl=3600 * 24, show_spinner=False)
def build_rag_index():
    if not os.path.exists(DOCS_FOLDER):
        os.makedirs(DOCS_FOLDER)
        return [], None

    all_chunks = []
    for path in glob.glob(os.path.join(DOCS_FOLDER, "*.pdf")):
        reader = PdfReader(path)
        pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        for c in chunk_text(pdf_text):
            all_chunks.append(f"[{os.path.basename(path)}]\n{c}")

    for path in glob.glob(os.path.join(DOCS_FOLDER, "*.txt")):
        with open(path, "r", encoding="utf-8") as f:
            for c in chunk_text(f.read()):
                all_chunks.append(f"[{os.path.basename(path)}]\n{c}")

    if not all_chunks:
        return [], None

    # Embed secara berkelompok (batch) supaya jimat kuota API percuma
    embeddings = []
    batch_size = 50
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i:i + batch_size]
        res = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
        )
        embeddings.extend([e.values for e in res.embeddings])

    matrix = np.array(embeddings, dtype=np.float32)
    # Normalise vektor untuk carian cosine similarity yang pantas
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    normalized_matrix = matrix / norms
    return all_chunks, normalized_matrix

def retrieve_relevant_context(query, chunks, normalized_matrix, top_k=4):
    if not chunks or normalized_matrix is None:
        return ""
    res = client.models.embed_content(
        model=EMBED_MODEL,
        contents=query,
    )
    q_vec = np.array(res.embeddings[0].values, dtype=np.float32)
    q_norm = np.linalg.norm(q_vec)
    if q_norm > 0:
        q_vec = q_vec / q_norm

    scores = np.dot(normalized_matrix, q_vec)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return "\n\n---\n\n".join(chunks[idx] for idx in top_indices)

with st.spinner("Menyediakan pangkalan pengetahuan / Preparing knowledge base..."):
    doc_chunks, doc_matrix = build_rag_index()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": WELCOME_MESSAGE}
    ]

for message in st.session_state.messages:
    avatar = USER_AVATAR if message["role"] == "user" else AI_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

SYSTEM_INSTRUCTION = (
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

if prompt := st.chat_input("Tanya soalan / Ask a question / 提问 / கேள்வி கேளுங்கள் / اسأل سؤالاً / 質問する / 질문하기..."):
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Cari 4 perenggan paling relevan sahaja menggunakan RAG
    relevant_context = retrieve_relevant_context(prompt, doc_chunks, doc_matrix, top_k=4)

    chat_history = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}"
        for m in st.session_state.messages[1:][-4:]
    )

    full_prompt = (
        f"Relevant Reference Excerpts:\n{relevant_context}\n\nRecent Conversation:\n{chat_history}"
        if relevant_context else f"Recent Conversation:\n{chat_history}"
    )

    reply = None
    with st.chat_message("assistant", avatar=AI_AVATAR):
        for model_name in MODELS:
            try:
                config = types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.3,
                )
                if "lite" not in model_name:
                    config.thinking_config = types.ThinkingConfig(thinking_level="MINIMAL")

                response_stream = client.models.generate_content_stream(
                    model=model_name,
                    contents=full_prompt,
                    config=config,
                )

                def stream_text():
                    for chunk in response_stream:
                        if chunk.text:
                            yield chunk.text

                reply = st.write_stream(stream_text())
                break
            except APIError as e:
                if e.code in (429, 503):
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
