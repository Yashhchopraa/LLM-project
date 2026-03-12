# LLM-project

# Enterprise AI Document Assistant

An AI-powered document assistant that allows users to ask questions about enterprise documents and receive intelligent answers based on the document content.

This project demonstrates a **Retrieval-Augmented Generation (RAG)** architecture using embeddings, a vector database, and a local language model.

---

# Project Overview

Many organizations store large amounts of information inside documents such as policies, manuals, and reports. Finding specific information manually can be slow.

This system allows users to:

* Upload enterprise documents
* Convert documents into searchable embeddings
* Store them in a vector database
* Ask natural language questions
* Retrieve relevant document sections
* Generate answers using an LLM

---

# Architecture

The system follows a **RAG (Retrieval-Augmented Generation) pipeline**.

```
PDF Documents
      ↓
Text Extraction
      ↓
Chunking
      ↓
Embeddings (Sentence Transformers)
      ↓
FAISS Vector Database
      ↓
Semantic Retrieval
      ↓
LLM (FLAN-T5)
      ↓
Answer Generation
      ↓
Streamlit Chat Interface
```

---

# Technologies Used

* **Python**
* **Streamlit** – Web interface
* **LangChain Community** – Vector store utilities
* **Sentence Transformers** – Embedding generation
* **FAISS** – Vector database for semantic search
* **Transformers (HuggingFace)** – Local language model
* **PyPDF** – Document loading

---

# Features

* Chat-style AI interface
* Semantic document search
* Source citation (page numbers)
* Retrieval-Augmented Generation
* Runs fully **locally without paid APIs**

---

# Project Structure

```
LLM Project
│
├── Data
│   └── Sample.pdf
│
├── vector_db
│   └── FAISS index files
│
├── pipeline.py
│   # Creates vector embeddings from documents
│
├── run_pipeline.py
│   # Runs the embedding pipeline
│
├── app.py
│   # Streamlit AI assistant
│
└── README.md
```

---

# Installation

Clone the repository:

```
git clone https://github.com/your-username/enterprise-ai-document-assistant.git
cd enterprise-ai-document-assistant
```

Create a virtual environment:

```
python -m venv venv
```

Activate the environment:

Windows:

```
venv\Scripts\activate
```

Install dependencies:

```
pip install -r requirements.txt
```

---

# Running the Project

Step 1 — Create the vector database

```
python run_pipeline.py
```

This will:

* Read the PDF
* Split the text
* Generate embeddings
* Store them in FAISS

---

Step 2 — Start the AI assistant

```
streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

You can now ask questions about the document.

---

# Example Questions

* What is the leave policy?
* What are the responsibilities of employees?
* What compliance rules are mentioned?
* What is the company mission statement?

---

# Example Output

```
User: What is the leave policy?

AI:
Employees may request leave according to company policies and procedures. 
Leave approvals depend on company guidelines and management authorization.

Sources:
Page 64
Page 71
Page 4
```

---

# Future Improvements

* Upload documents directly in the UI
* Highlight the exact document section used
* Support multiple documents
* Add conversation memory
* Deploy using Docker or cloud infrastructure

---

# Project Topic

This project was developed for:

**Scalable Architectures, LLMs, and Enterprise Data Pipelines**

It demonstrates how modern AI systems combine vector databases and language models to enable intelligent document search.

---

# License

This project is for educational purposes.
