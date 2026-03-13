import streamlit as st
import os

# Set page config before importing components
st.set_page_config(page_title="Multimodal VQA Chatbot", page_icon="🤖", layout="centered")

from models.vqa_engine import VisualQuestionAnsweringEngine
from services.chat_memory import ChatMemory
from services.image_loader import load_and_preprocess_image
from utils.helpers import check_image_size, get_allowed_extensions
from ui.components import render_header, render_image_preview, render_chat_history

# --- Initialization and Caching ---
@st.cache_resource
def get_vqa_engine():
    engine = VisualQuestionAnsweringEngine()
    engine.load_model()
    return engine

def init_session_state():
    if "chat_memory" not in st.session_state:
        st.session_state.chat_memory = ChatMemory()
    if "image_path" not in st.session_state:
        st.session_state.image_path = None
    if "image_obj" not in st.session_state:
        st.session_state.image_obj = None

# --- Main App Logic ---
def main():
    init_session_state()
    render_header()
    
    # Load model (cached)
    with st.spinner("Loading Vision Model (this may take a minute on first run)..."):
        try:
            vqa_engine = get_vqa_engine()
        except Exception as e:
            st.error(f"Failed to load VQA model: {e}")
            return
            
    # Sidebar for sidebar controls like clear chat
    with st.sidebar:
        st.header("Controls")
        if st.button("Clear Chat"):
            st.session_state.chat_memory.clear()
            st.rerun()
            
    # File Uploader
    uploaded_file = st.file_uploader(
        "Upload an image", 
        type=get_allowed_extensions(),
        help="Max size 5MB. Formats: PNG, JPG, WEBP"
    )
    
    if uploaded_file:
        # Save temp image if it's a new upload
        temp_path = "temp.jpg"
        if st.session_state.image_path != temp_path or st.session_state.image_obj is None:
            # We save it temporarily to allow checking size and reusing
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
                
            if not check_image_size(temp_path, max_size_mb=5):
                st.error("Image size exceeds 5MB limit.")
                os.remove(temp_path)
                return
                
            st.session_state.image_path = temp_path
            
            # Use preprocessor
            image_obj = load_and_preprocess_image(temp_path)
            if image_obj is None:
                st.error("Failed to process image format.")
                return
            st.session_state.image_obj = image_obj
            # Clear chat when new image is uploaded
            st.session_state.chat_memory.clear()

        # UI: Render Image Preview
        render_image_preview(st.session_state.image_obj)
        
        # UI: Render existing chat history
        render_chat_history(st.session_state.chat_memory.get_history())
        
        # Chat Input
        question = st.chat_input("Ask a question about the image...")
        if question:
            # Show user message immediately
            with st.chat_message("user"):
                st.markdown(question)
                
            # Context builder
            context = st.session_state.chat_memory.get_context_string()
            prompt = f"{context}Question: {question}\nAnswer:" if context else question
                
            # Generate answer
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        answer, confidence = vqa_engine.answer_question(st.session_state.image_obj, prompt)
                        st.markdown(f"**{answer}**")
                        st.caption(f"Confidence: {confidence:.1%}")
                        # Save to memory
                        st.session_state.chat_memory.add_interaction(question, answer)
                    except Exception as e:
                        st.error(f"Inference error: {e}")

if __name__ == "__main__":
    main()