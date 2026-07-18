import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

st.set_page_config(page_title="C++ ChatBot", page_icon="💻")

st.title("💻 C++ ChatBot")
st.write("Ask any question related to C++.")

@st.cache_resource
def load_vector_database():
    # Load text file
    loader = TextLoader("CppTextData.txt", encoding="utf-8")
    documents = loader.load()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )
    chunks = splitter.split_documents(documents)

    # Create embeddings
    embedding = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # Create FAISS vector database
    db = FAISS.from_documents(chunks, embedding)

    return db

db = load_vector_database()

query = st.text_input("Enter your C++ question")

if st.button("Search"):
    if query.strip():
        results = db.similarity_search(query, k=3)

        st.subheader("Relevant Information")

        for i, doc in enumerate(results, start=1):
            st.markdown(f"**Result {i}:**")
            st.write(doc.page_content)
            st.divider()
    else:
        st.warning("Please enter a question.")