import os
import traceback
from dotenv import load_dotenv
import streamlit as st

# =======================
# ENV
# =======================
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Safe API handling
if not GROQ_API_KEY and not GOOGLE_API_KEY:
    st.error("❌ No API keys found. Add GROQ_API_KEY or GOOGLE_API_KEY in .env")
    st.stop()

# =======================
# IMPORTS
# =======================
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# =======================
# PAGE CONFIG
# =======================
st.set_page_config(
    page_title="LLM Chat App",
    page_icon="logo/logo.png",
    layout="wide"
)

# =======================
# CUSTOM CSS (UNCHANGED)
# =======================
st.markdown("""
<style>
body { background-color: #0f172a; }

.chat-container { max-width: 900px; margin: auto; }

.user-msg {
    background: #2563eb;
    color: white;
    padding: 12px 16px;
    border-radius: 16px;
    margin: 8px 0;
    width: fit-content;
    max-width: 80%;
    margin-left: auto;
}

.assistant-msg {
    background: #1e293b;
    color: #e5e7eb;
    padding: 12px 16px;
    border-radius: 16px;
    margin: 8px 0;
    width: fit-content;
    max-width: 80%;
}
</style>
""", unsafe_allow_html=True)

# =======================
# SIDEBAR
# =======================
with st.sidebar:
    st.markdown("## Settings")
    st.markdown("**Primary Model:** Groq (Llama 3.1)")
    st.markdown("**Fallback Model:** Gemini Flash")
    st.divider()

    if st.button("New Chat"):
        st.session_state.chat_history = []
        st.rerun()

# =======================
# HEADER
# =======================
st.markdown("""
<div class="header">
    <h1>LLM Chat Assistant</h1>
    <p>Fast • Free • Multi-Model</p>
</div>
""", unsafe_allow_html=True)

# =======================
# SESSION STATE
# =======================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# =======================
# MODELS
# =======================
groq_llm = None
gemini_llm = None

if GROQ_API_KEY:
    groq_llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model="llama-3.1-8b-instant",
        temperature=0
    )

if GOOGLE_API_KEY:
    gemini_llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=GOOGLE_API_KEY,
        temperature=0
    )

# =======================
# PROMPT
# =======================
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful, concise assistant."),
    ("user", "{question}")
])

parser = StrOutputParser()

# =======================
# CHAT UI
# =======================
chat_container = st.container()
with chat_container:
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)

    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f"<div class='user-msg'>{msg['content']}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='assistant-msg'>{msg['content']}</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

# =======================
# INPUT
# =======================
user_input = st.chat_input("Type your message…")

if user_input:
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    with st.spinner("Thinking..."):
        response = None

        # -------- TRY GROQ FIRST --------
        if groq_llm:
            try:
                chain = prompt | groq_llm | parser
                response = chain.invoke({"question": user_input})
            except Exception as e:
                print("Groq failed:", e)

        # -------- FALLBACK TO GEMINI --------
        if response is None and gemini_llm:
            try:
                chain = prompt | gemini_llm | parser
                response = chain.invoke({"question": user_input})
            except Exception as e:
                print("Gemini failed:", e)

        # -------- FINAL FALLBACK --------
        if response is None:
            response = "❌ Both models failed. Please check API keys."

    st.session_state.chat_history.append({"role": "assistant", "content": response})
    st.rerun()

# =======================
# FOOTER
# =======================
st.markdown("""
<div class="footer">
    © 2026 • LLM Chat App
</div>
""", unsafe_allow_html=True)