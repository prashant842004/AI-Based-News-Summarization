import streamlit as st
import pickle
import os
import time
from dotenv import load_dotenv
from langchain.chains import RetrievalQA
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

load_dotenv()

# ---------------- UI ----------------
st.title("News Research Tool 📈")
st.sidebar.title("News Article URLs")

urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i + 1}")
    if url:
        urls.append(url)

process_url_clicked = st.sidebar.button("Process URLs")

file_path = "faiss_store.pkl"
status = st.empty()

# ---------------- LLM ----------------
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.1-8b-instant",
    temperature=0
)

# ---------------- URL Processing ----------------
if process_url_clicked and urls:
    loader = UnstructuredURLLoader(urls=urls)
    status.text("Loading articles...")
    data = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    status.text("Splitting text...")
    docs = splitter.split_documents(data)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    status.text("Creating vector store...")
    vectorstore = FAISS.from_documents(docs, embeddings)

    with open(file_path, "wb") as f:
        pickle.dump(vectorstore, f)

    status.success("Processing completed ✅")

# ---------------- Question Answering ----------------
query = st.text_input("Ask a question")


if query:
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            vectorstore = pickle.load(f)

            qa_chain = RetrievalQA.from_llm(
            llm=llm,
            retriever=vectorstore.as_retriever()
             )

            result = qa_chain.invoke({"query": query})

            answer = result.get("result") or "No answer generated."

            st.header("Answer")
            st.write(answer)
