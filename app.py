import streamlit as st

from pipeline import SAMPLE_PDF, create_retriever

GENERATION_MODEL = "google/flan-t5-small"
GENERATION_REVISION = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"
INPUT_TOKEN_LIMIT = 512


@st.cache_resource
def load_retriever():
    return create_retriever()


@st.cache_resource
def load_answer_model():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    options = {"revision": GENERATION_REVISION, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL, **options)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        GENERATION_MODEL, use_safetensors=True, **options
    )
    return tokenizer, model.eval()


def make_prompt(question, evidence):
    citations = "\n".join(f"[Page {p.page}] {p.text}" for p in evidence)
    return (
        f"Context: {citations}\nQuestion: {question}\n"
        "Answer with the shortest phrase from the context. Do not include other text. "
        "If the answer is missing, say Not in the document.\nAnswer:"
    )


def answer_question(question, passages):
    import torch

    tokenizer, model = load_answer_model()
    used = []
    for passage in passages:
        candidate = used + [passage]
        if len(tokenizer.encode(make_prompt(question, candidate))) <= INPUT_TOKEN_LIMIT:
            used = candidate
    if not used:
        return "No source passage fits. Try a shorter question.", used

    inputs = tokenizer(make_prompt(question, used), return_tensors="pt")
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=27, do_sample=False, num_beams=2)
    return tokenizer.decode(output[0], skip_special_tokens=True), used


def main():
    st.set_page_config(page_title="AI Document Assistant", page_icon="📄")
    st.title("AI Document Assistant")
    st.caption("Ask about the bundled fictional policy handbook. Suggested answers may be wrong; check the source text.")
    st.download_button(
        "Download the sample PDF", SAMPLE_PDF.read_bytes(), "sample-policy.pdf", "application/pdf"
    )

    question = st.chat_input("Try: How far in advance should I request annual leave?", max_chars=300)
    if not question or not question.strip():
        return
    with st.chat_message("user"):
        st.text(question)
    try:
        with st.spinner("Finding source pages and generating a short answer…"):
            passages = load_retriever().search(question)
            answer, used = answer_question(question, passages)
    except (OSError, RuntimeError):
        st.error("Could not load the document or models. Check setup and allow the first model downloads, then try again.")
        return
    with st.chat_message("assistant"):
        st.text(answer)
        if used:
            st.markdown("**Source excerpts supplied to the model**")
        for passage in used:
            with st.expander(f"Sample handbook · page {passage.page}"):
                st.text(passage.text)


if __name__ == "__main__":
    main()
