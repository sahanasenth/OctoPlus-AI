import streamlit as st
import pdfplumber

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama


st.title("OctoPlus ")
st.subheader("Generative Research Paper Chatbot (Local - Ollama)")


uploaded_file = st.file_uploader(
    "Upload a research paper (PDF)",
    type=["pdf"]
)


user_question = st.text_input(
    "Ask a question about the paper:",
    placeholder="e.g., summarize the introduction"
)

full_text = ""


if uploaded_file is not None:
    st.success("PDF uploaded successfully!")

    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                full_text += text + "\n"


@st.cache_resource
def create_vectorstore(text_chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    return FAISS.from_texts(text_chunks, embeddings)


if full_text and user_question:

    with st.spinner("Processing... please wait ⏳"):


        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150
        )
        text_chunks = text_splitter.split_text(full_text)


        vectorstore = create_vectorstore(text_chunks)


        docs = vectorstore.similarity_search(user_question, k=5)

        context = ""
        sources = []

        for i, doc in enumerate(docs):
            context += doc.page_content + "\n"
            sources.append(f"Chunk {i+1}")


        llm = Ollama(model="gemma:2b")   # ✅ FINAL FIX


        prompt = f"""
You are a strict research assistant.

Answer ONLY using the given context.
Do NOT add extra information.
If answer is not clearly present, say "Not found in document".

Context:
{context}

Question:
{user_question}
"""


        response = llm.invoke(prompt)


    st.subheader(" Answer from Research Paper")
    st.write(response)


    st.subheader(" Source Chunks Used")
    for src in sources:
        st.write(src)