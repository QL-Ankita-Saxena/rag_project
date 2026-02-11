# streamlit_chat.py
import streamlit as st
from chatbot import RAGChatbot


# Page config (must be first Streamlit command)
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.markdown("""
    <style>
    .stApp {
        background-color: #1E1E1E;  /* Dark background */
    }
    </style>
    """, unsafe_allow_html=True)

# Title
st.title("🤖 RAG Chatbot - Ask About Company Policies")

# Initialize chatbot (only once)
@st.cache_resource
def load_chatbot():
    return RAGChatbot(index_name="rag-chatbot-new")

chatbot = load_chatbot()

# Initialize chat history in session state
if 'messages' not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# # Chat input
if prompt := st.chat_input("Ask a question about company policies..."):
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get bot response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = chatbot.ask(prompt, show_sources=False,show_full_chunks=True)
        st.markdown(answer)
    
    # Add assistant response to chat
    st.session_state.messages.append({"role": "assistant", "content": answer})

# Sidebar with info
with st.sidebar:
    st.header("📊 Chatbot Info")
    st.write("**Index:** rag-chatbot-new")
    st.write("**Model:** gpt-4o-mini")
    st.write("**Embeddings:** text-embedding-3-small")
    
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()