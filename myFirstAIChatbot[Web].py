import streamlit as st
from google import genai
from dotenv import load_dotenv

# 1. Change the browser tab icon and title (must be the first Streamlit command)
st.set_page_config(page_title="My AI Chatbot", page_icon="🤖")

load_dotenv()
client = genai.Client()

st.title("My First AI Chatbot")

# Define your custom avatars (can be an emoji or a local file path like "avatar.png")
USER_AVATAR = "🧑‍💻"
AI_AVATAR = "🤖"

if "messages" not in st.session_state:
    st.session_state.messages = []

# 2. Apply custom avatars when displaying message history
for message in st.session_state.messages:
    avatar = USER_AVATAR if message["role"] == "user" else AI_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

if prompt := st.chat_input("Anda: "):
    # 3. Apply custom avatar to the new user message
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    # 4. Apply custom avatar to the new AI response
    with st.chat_message("assistant", avatar=AI_AVATAR):
        st.markdown(response.text)
    st.session_state.messages.append({"role": "assistant", "content": response.text})
