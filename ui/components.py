import streamlit as st

def render_header():
    st.title("Multimodal Visual Question Answering")
    st.markdown("Upload an image and ask questions about its content, objects, or text.")

def render_image_preview(image):
    if image is not None:
        st.image(image, caption="Uploaded Image", width="stretch")

def render_chat_history(history):
    for message in history:
        with st.chat_message("user"):
            st.markdown(message["question"])
        with st.chat_message("assistant"):
            st.markdown(message["answer"])
