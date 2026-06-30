import asyncio
import requests
import streamlit as st
from src.core.config import OLLAMA_BASE_URL, GENERATION_MODEL, EMBEDDING_MODEL
from src.pipelines.chat_pipeline import ChatPipeline

# 1. CACHE RESOURCE: This decorator ensures the environment is only pinged ONCE 
# when the app boots up, rather than on every single user interaction.
@st.cache_resource
def verify_ollama_environment():
    """Validates connection to Ollama and ensures required models are cached locally."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if response.status_code != 200:
            return False, f"Ollama server returned unhealthy status: {response.status_code}"
        
        models_info = response.json().get("models", [])
        installed_models = [model["name"] for model in models_info]
        
        required_models = [GENERATION_MODEL, EMBEDDING_MODEL]
        missing_models = [m for m in required_models if not any(m in inst or inst.startswith(m) for inst in installed_models)]
                
        if missing_models:
            return False, f"Missing required models: {', '.join(missing_models)}. Please run `ollama pull <model>`."
            
        return True, "Environment Healthy"
    except Exception as e:
        return False, f"Connection Refused to {OLLAMA_BASE_URL}. Error: {str(e)}"

# App Configuration
st.set_page_config(page_title="Memory Chatbot", page_icon="🧠", layout="wide")

# Run Verification
is_healthy, error_message = verify_ollama_environment()
if not is_healthy:
    st.error(f"🚨 **Application Startup Failed**: {error_message}")
    st.info("💡 *The background engine must be completely configured before running.*")
    st.stop()

# 2. CACHE PIPELINE: Prevents re-instantiating Chroma clients and LLM wrappers on every chat message.
@st.cache_resource
def get_pipeline():
    return ChatPipeline()

pipeline = get_pipeline()

st.title("🧠 Per-User Memory Chatbot")
st.write("An assignment simulation verifying isolated, durable state retention across distinct sessions.")
st.markdown("---")

# Sidebar & State Management
with st.sidebar:
    st.header("Session Environment")
    user_id = st.text_input("Active User ID:", value="maya").strip()

    # Cleaned up state initialization logic
    if "current_user" not in st.session_state or st.session_state.current_user != user_id:
        st.session_state.current_user = user_id
        st.session_state.chat_history = []
        st.toast(f"Switched identity context to: '{user_id}'")

# Initialize History array if empty
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Render past messages
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input Handler
if user_message := st.chat_input("Enter your message..."):
    # Render user message
    with st.chat_message("user"):
        st.markdown(user_message)
    st.session_state.chat_history.append({"role": "user", "content": user_message})

    # Generate & Render assistant response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing context and generating response..."):
            response = asyncio.run(
                pipeline.handle_message(
                    user_id=st.session_state.current_user,
                    user_message=user_message
                )
            )
            st.markdown(response)
            
    st.session_state.chat_history.append({"role": "assistant", "content": response})