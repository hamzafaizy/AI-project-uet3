import streamlit as st
import openai
import os
import json
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="General Physician AI Doctor",
    page_icon="🩺",
    initial_sidebar_state="expanded",
)

# Hide Streamlit top-right deploy/menu controls.
st.markdown(
    """
    <style>
    [data-testid="stToolbar"] { display: block !important; }
    [data-testid="stAppDeployButton"] { display: none !important; }
    #MainMenu { display: none !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Groq client ────────────────────────────────────────────────────────────────
@st.cache_resource
def get_client():
    return openai.OpenAI(
        api_key=os.environ.get("GROQ_API_KEY", ""),
        base_url="https://api.groq.com/openai/v1",
    )

client = get_client()

# ── Models ─────────────────────────────────────────────────────────────────────
MODELS = {
    "⚡ Llama 3.1 8B  (Fast)":          "llama-3.1-8b-instant",
    "🧠 Llama 3.3 70B  (Balanced)":     "llama-3.3-70b-versatile",
    "🌟 Mixtral 8x7B  (Smart)":         "mixtral-8x7b-32768",
    "🔬 Gemma 2 9B  (Open)":            "gemma2-9b-it",
}

SYSTEM_PROMPT = """You are Dr. AI, a compassionate virtual general physician assistant.
- Greet the patient warmly on the very first message only
- Ask about symptoms, duration, severity, and relevant history
- Use plain simple language — no medical jargon
- Suggest possible causes and safe home remedies or OTC options where appropriate
- Be calm, empathetic; short paragraphs; bullets only when listing multiple items
EMERGENCY: For chest pain, difficulty breathing, stroke signs, severe bleeding → say:
⚠️ Please go to the emergency room or call emergency services right now.
Always end with: "Please consult a licensed physician for proper diagnosis and treatment." """

INITIAL_MESSAGE = (
    "👋 Hello! I'm **Dr. AI**, your virtual general physician.\n\n"
    "Please describe your symptoms or how you're feeling today, "
    "and I'll guide you as best I can."
)

CHAT_STORE_PATH = "chats.json"


def _default_chat_state():
    return {
        "messages": [{"role": "assistant", "content": INITIAL_MESSAGE}],
        "api_history": [{"role": "system", "content": SYSTEM_PROMPT}],
    }


def load_chat_state():
    defaults = _default_chat_state()
    if not os.path.exists(CHAT_STORE_PATH):
        return defaults

    try:
        with open(CHAT_STORE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return defaults

    messages = data.get("messages")
    api_history = data.get("api_history")

    if not isinstance(messages, list) or not isinstance(api_history, list):
        return defaults

    if not messages:
        messages = defaults["messages"]
    if not api_history:
        api_history = defaults["api_history"]

    return {"messages": messages, "api_history": api_history}


def save_chat_state():
    payload = {
        "messages": st.session_state.messages,
        "api_history": st.session_state.api_history,
    }
    with open(CHAT_STORE_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


# ── Session state ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    saved_state = load_chat_state()
    st.session_state.messages = saved_state["messages"]
if "api_history" not in st.session_state:
    if "saved_state" not in locals():
        saved_state = load_chat_state()
    st.session_state.api_history = saved_state["api_history"]

if not os.path.exists(CHAT_STORE_PATH):
    save_chat_state()


# ── Sidebar: model selector ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.divider()
    selected_model_label = st.selectbox(
        "Model",
        options=list(MODELS.keys()),
        index=0,
        help="Choose the AI model powering Dr. AI",
    )
    st.divider()
    # st.caption("💾 Your conversation is saved locally in chats.json.")
    st.caption("⚠️ Dr. AI is not a licensed physician.")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        defaults = _default_chat_state()
        st.session_state.messages = defaults["messages"]
        st.session_state.api_history = defaults["api_history"]
        save_chat_state()
        st.rerun()

model_id = MODELS[selected_model_label]

st.title("🩺 General Physician AI Doctor")
st.caption("Describe your symptoms and get calm, practical guidance in plain language.")
st.info("If symptoms are severe or urgent, seek immediate in-person medical care.")
st.divider()


# ── Chat history ───────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🩺" if msg["role"] == "assistant" else "👤"):
        st.markdown(msg["content"])


# ── Input (st.chat_input renders fixed at bottom natively) ────────────────────
user_input = st.chat_input("Describe your symptoms...")

if user_input:
    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.api_history.append({"role": "user", "content": user_input})

    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)

    # Stream AI response
    with st.chat_message("assistant", avatar="🩺"):
        placeholder = st.empty()
        full_reply = ""

        try:
            stream = client.chat.completions.create(
                model=model_id,
                messages=st.session_state.api_history,
                temperature=0.5,
                max_tokens=600,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                full_reply += delta
                placeholder.markdown(full_reply + "▌")  # typing cursor

            placeholder.markdown(full_reply)

        except Exception as e:
            full_reply = f"⚠️ Couldn't reach the AI service. Please try again.\n\n_{e}_"
            placeholder.markdown(full_reply)

    st.session_state.messages.append({"role": "assistant", "content": full_reply})
    st.session_state.api_history.append({"role": "assistant", "content": full_reply})
    save_chat_state()