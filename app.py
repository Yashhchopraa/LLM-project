import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

st.set_page_config(page_title="Enterprise AI Assistant", page_icon="🤖", layout="wide")

# Sidebar
st.sidebar.title("📄 Document AI")
st.sidebar.write("Ask questions about your uploaded enterprise documents.")

st.sidebar.info(
"""
**Project:** Enterprise AI Assistant  
Uses:
- Vector Database (FAISS)
- Embeddings
- Retrieval AI
"""
)

# Main Title
st.title("🤖 Enterprise AI Document Assistant")
st.write("Ask questions about your enterprise documents and get intelligent answers.")

# Load embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load vector database
db = FAISS.load_local(
    "vector_db",
    embeddings,
    allow_dangerous_deserialization=True
)

tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

# Chat input
query = st.chat_input("Ask something about the document...")

if query:

    with st.chat_message("user"):
        st.write(query)

    with st.spinner("Searching document..."):

        docs = db.similarity_search(query, k=3)
        
        context = " ".join([doc.page_content for doc in docs])

        context = context.replace("\n", " ")
        context = context.replace("........", " ")
        context = context[:1200]

        prompt = f"""
        You are an assistant that answers questions about company policy documents.

        Use the context below to answer the question clearly.

        Context:
        {context}

        Question:
        {query}

        Give a short clear answer in 8 to 10 sentences.
        """

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)

        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            num_beams=4,
        )

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    with st.chat_message("assistant"):
        st.markdown(response)
        
        st.markdown("**Sources:**")

        for doc in docs:
            st.markdown(f"- Page {doc.metadata.get('page', 'unknown')}")
