import json
import streamlit as st
from utils import (
    read_pdf_bytes,
    clean_text,
    summarize_ollama,          # LLM summarizer (Ollama)
    summarize_transformers,    # HF Transformers fallback
    compile_skill_patterns,
    extract_skills,            # dictionary hit counter
    parse_user_skills,
    build_markdown,
    extract_skills_llm_ollama, # LLM skill extractor (Ollama)
    merge_and_rank_skills      # merge LLM + dictionary scores
)

# ---------- Page config ----------
st.set_page_config(page_title="Joblyze", page_icon="🧭", layout="wide")
st.title("Joblyze")
st.caption("Paste or upload a job posting, then click **Analyze**. Optionally upload your resume for Matches & Gaps.")

# ---------- Inputs (Job Description) ----------
st.subheader("Job Description")
jd_col1, jd_col2 = st.columns(2, gap="large")
with jd_col1:
    uploaded_jd = st.file_uploader("Upload job posting (PDF or TXT)", type=["pdf", "txt"], key="jd_upload")
with jd_col2:
    jd_text = st.text_area("Or paste the job description", height=220, placeholder="Paste the full job description here…", key="jd_text")

# ---------- Resume Upload / Text (for comparison) ----------
st.subheader("Your Resume (optional for Matches & Gaps)")
res_col1, res_col2 = st.columns(2, gap="large")
with res_col1:
    uploaded_resume = st.file_uploader("Upload your resume (PDF or TXT)", type=["pdf", "txt"], key="resume_upload")
with res_col2:
    resume_text_fallback = st.text_area(
        "Or paste skills/resumé text (e.g., Python, SQL, AWS, Docker…)",
        height=120,
        placeholder="Paste skills or a resumé snippet (used only if no resume file is uploaded)",
        key="resume_text",
    )

# ---------- Controls on main screen ----------
ctrl_col1, ctrl_col2 = st.columns([1, 2], gap="large")
with ctrl_col1:
    top_k = st.slider("Show top N skills", 5, 50, 20, 5)

# Advanced options (no sidebar)
with st.expander("Advanced options (models & AI toggles)"):
    st.markdown("**Summarization**")
    use_ollama_sum = st.toggle("Use Ollama for summarization", value=True, help="When off, use Transformers.")
    ollama_sum_model = st.text_input("Ollama summarizer model", value="llama3.1:8b", help="e.g., llama3.1:8b, mistral, qwen2.5")
    hf_model = st.selectbox("Transformers model (fallback)", ["sshleifer/distilbart-cnn-12-6", "facebook/bart-large-cnn"], index=0)

    st.markdown("---")
    st.markdown("**Skills extraction**")
    use_llm_skills = st.toggle("Use LLM for skill extraction", value=True, help="If off, uses dictionary only.")
    ollama_skill_model = st.text_input("Ollama skills model", value="llama3.1:8b", help="e.g., llama3.1:8b, mistral, qwen2.5")

# Analyze button centered
analyze = st.button("🔎 Analyze", type="primary", use_container_width=True)

# ---------- Load skills.json ----------
@st.cache_data(show_spinner=False)
def load_skill_dict() -> dict:
    try:
        with open("skills.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        # minimal fallback
        return {"python": ["python"], "sql": ["sql"], "aws": ["aws"], "react": ["react"], "docker": ["docker"], "kubernetes": ["kubernetes", "k8s"]}

skills_map = load_skill_dict()
compiled = compile_skill_patterns(skills_map)

# ---------- Analyze ----------
if analyze:
    # Build job text
    source_text = ""
    if uploaded_jd is not None:
        if uploaded_jd.type == "application/pdf":
            source_text = read_pdf_bytes(uploaded_jd.read())
        else:
            try:
                source_text = uploaded_jd.read().decode("utf-8", errors="ignore")
            except Exception:
                source_text = ""
    if not source_text:
        source_text = jd_text or ""
    source_text = clean_text(source_text)

    if not source_text or len(source_text) < 60:
        st.error("I couldn't find enough job text. Please paste a full job description or upload a PDF.")
        st.stop()

    # Build resume text (if any)
    resume_text = ""
    if uploaded_resume is not None:
        if uploaded_resume.type == "application/pdf":
            resume_text = read_pdf_bytes(uploaded_resume.read())
        else:
            try:
                resume_text = uploaded_resume.read().decode("utf-8", errors="ignore")
            except Exception:
                resume_text = ""
    if not resume_text:
        resume_text = resume_text_fallback or ""
    resume_text = clean_text(resume_text)

    # Progress UI
    progress_bar = st.progress(0, text="🔎 Running analysis…")

    # ---------- Step 1 — Summarization ----------
    try:
        if use_ollama_sum:
            summary = summarize_ollama(source_text, model=ollama_sum_model)
            sum_used = f"Ollama ({ollama_sum_model})"
        else:
            summary = summarize_transformers(source_text, model_name=hf_model)
            sum_used = f"Transformers ({hf_model})"
    except Exception as e:
        import re as _re
        sentences = _re.split(r"(?<=[.!?])\s+", source_text or "")
        summary = " ".join(sentences[:3]).strip()
        sum_used = f"Fallback (error: {e})"
        st.warning(f"Summarizer failed ({e}); using simple fallback.")
    progress_bar.progress(25, text=f"✅ Summarization complete — {sum_used}")

    # ---------- Step 2 — Skill extraction (LLM + dictionary) ----------
    llm_skills = {}
    if use_llm_skills:
        try:
            llm_skills = extract_skills_llm_ollama(source_text, model=ollama_skill_model)
        except Exception as e:
            st.warning(f"LLM skill extraction failed ({e}); using dictionary only.")
            llm_skills = {}

    dict_hits = extract_skills(source_text, compiled)              # [(name, count)]
    merged = merge_and_rank_skills(dict_hits, llm_skills)          # [(name, score, src)]
    top_ranked = [(name, round(score, 2)) for (name, score, _src) in merged[:top_k]]
    progress_bar.progress(50, text="✅ Skill extraction complete (LLM merged)")

    # ---------- Step 3 — Profile comparison (with resume) ----------
    # If resume uploaded/pasted, build user_skills from resume:
    user_skills = set()
    if resume_text:
        if use_llm_skills:
            try:
                resume_llm = extract_skills_llm_ollama(resume_text, model=ollama_skill_model)
                # Flatten categories into a set of normalized skill names
                flat = set()
                for cat, items in (resume_llm or {}).items():
                    if isinstance(items, list):
                        for it in items:
                            if isinstance(it, str) and it.strip():
                                flat.add(it.strip().lower())
                user_skills = flat
            except Exception:
                # fallback: parse as comma/newline separated text
                user_skills = set(parse_user_skills(resume_text))
        else:
            # dictionary-only fallback: parse simple list from pasted text
            user_skills = set(parse_user_skills(resume_text))

    extracted_names = {name for name, _score in top_ranked} | {name for (name, _cnt) in dict_hits}
    matches = sorted(extracted_names & user_skills) if user_skills else []
    gaps = sorted(extracted_names - user_skills) if user_skills else []
    progress_bar.progress(75, text="✅ Comparison complete")

    # ---------- Step 4 — Build download blob ----------
    export_list = [(name, int(round(score))) for (name, score) in top_ranked]
    md_blob = build_markdown(summary, export_list, matches, gaps)
    progress_bar.progress(100, text="✅ Analysis finished")

    # ---------- Display ----------
    st.markdown(f"*Summarizer used: **{sum_used}***")

    a, b = st.columns([2, 1], gap="large")
    with a:
        st.subheader("Summary")
        st.write(summary)

    with b:
        st.subheader("Top Skills (ranked)")
        if top_ranked:
            for name, score in top_ranked:
                st.write(f"**{name}** — score {score}")
        else:
            st.write("No skills found.")

    if use_llm_skills and llm_skills:
        with st.expander("LLM-extracted skills by category (job posting)"):
            for cat, items in llm_skills.items():
                if items:
                    st.markdown(f"**{cat}**: " + ", ".join(items))

    if resume_text:
        st.subheader("Match to Your Profile")
        if user_skills:
            c1, c2 = st.columns(2, gap="large")
            with c1:
                st.markdown("**Matches**")
                st.write(", ".join(matches) if matches else "—")
            with c2:
                st.markdown("**Gaps**")
                st.write(", ".join(gaps) if gaps else "—")
        else:
            st.info("No skills detected from your resume input.")

st.download_button(
    "⬇️ Download Markdown",
    data=md_blob.encode("utf-8"),
    file_name="joblyze_analysis.md",
    mime="text/markdown",
    use_container_width=True,
)


st.info(
    "Tip: Pull an Ollama model first (e.g., `ollama pull llama3.1:8b`) if using the AI options in Advanced. "
    "Resume upload supports PDF/TXT; if the PDF is image-only, use a text version."
)
