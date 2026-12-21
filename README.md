# AI Document Assistant

A small, local retrieval-augmented generation (RAG) demo. Ask a question about a fictional policy handbook, get a short generated answer, and open the PDF excerpts that the model saw. The bundled PDF contains five original synthetic pages, not employer data.

```text
PDF text → page-aware chunks → MiniLM embeddings → in-memory FAISS retrieval
        → FLAN-T5 answer from retrieved excerpts → Streamlit app
```

## Run from a fresh clone

Use Python 3.11 or 3.12. The first run needs internet to download the two public models from Hugging Face; the app sends no queries to a hosted model, and no API key or GPU is required.

```sh
git clone https://github.com/Yashhchopraa/LLM-project.git
cd LLM-project
python -m venv .venv
```

If your system names the interpreter `python3`, use it in the venv command. Activate the virtual environment:

- Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
- macOS or Linux: `source .venv/bin/activate`

On Linux or Windows, install the CPU-only PyTorch wheel first to avoid downloading GPU dependencies:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

On macOS, skip that command. Then install and start:

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501 and ask **“How far in advance should I request annual leave?”** The sample's answer is **seven calendar days**, on **page 1**. This is the expected answer from the PDF, not a promise that the model always returns it. Open **Source excerpts supplied to the model** to check the evidence. The app builds the demonstration index in memory and does not load a serialized vector store.

## Reproduce the retrieval evaluation

```sh
python run_pipeline.py --query "Where can a visitor pick up a badge?"
python run_pipeline.py --evaluate
python -m unittest discover -s tests -v
```

The [10 labeled questions](data/source-page-eval.json) cover five pages. The evaluation reports **Hit@1** and **Hit@3**: whether the expected, one-based PDF page is returned first or among the three retrieved passages. It exits with a nonzero status if any expected page is absent from the requested results. On the bundled fixture, the pinned MiniLM model and FAISS returned **10/10 at both Hit@1 and Hit@3**. This is a small smoke test, not a general benchmark or an answer-accuracy score. The expected answers are available for manual checks in the app.

`run_pipeline.py` uses the actual MiniLM and FAISS backend. The unit tests use a deterministic encoder fixture, so they need neither model weights nor network access once Python dependencies are installed.

## Scope

This is a single-document prototype, not a production chatbot. It does not support uploads, scanned-PDF OCR, or multi-turn memory. Generated answers may misread or invent details; verify them against the excerpts. Built for educational use.
