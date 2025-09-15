from __future__ import annotations
import re
from typing import Dict, List, Tuple
import json
from typing import Set

# ---------- Text IO ----------
def read_pdf_bytes(file_bytes: bytes) -> str:
    """Extract text from PDF bytes (Windows-safe temp handling)."""
    import tempfile, os
    try:
        from pdfminer.high_level import extract_text
    except Exception:
        return ""
    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)  # don't lock file
    try:
        tmp.write(file_bytes)
        tmp.flush()
        tmp.close()  # IMPORTANT on Windows
        return extract_text(tmp.name) or ""
    finally:
        try:
            os.remove(tmp.name)
        except OSError:
            pass

def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or " ")).strip()

# ---------- Summarization: Transformers (existing) ----------
_SUMMARIZER = None

def get_summarizer(model_name: str = "sshleifer/distilbart-cnn-12-6"):
    """Lazy-load transformers summarizer; returns a pipeline or None."""
    global _SUMMARIZER
    if _SUMMARIZER is not None:
        return _SUMMARIZER
    try:
        from transformers import pipeline  # lazy import
        _SUMMARIZER = pipeline("summarization", model=model_name, device=-1)
    except Exception:
        _SUMMARIZER = None
    return _SUMMARIZER

def chunk_text(text: str, max_chars: int = 2500) -> List[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        cut = text.rfind(".", start, end)
        if cut == -1 or cut - start < max_chars * 0.6:
            cut = end
        else:
            cut += 1
        chunks.append(text[start:cut].strip())
        start = cut
    return chunks

def _fallback_summary(t: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", t or "")
    return " ".join(sentences[:3]).strip()

def summarize_transformers(text: str, model_name: str) -> str:
    text = clean_text(text)
    if not text:
        return ""
    summarizer = get_summarizer(model_name)
    if summarizer is None:
        return _fallback_summary(text)
    parts = chunk_text(text)
    partial = []
    for p in parts:
        try:
            out = summarizer(p, max_length=180, min_length=60, do_sample=False)
            partial.append(out[0]["summary_text"].strip())
        except Exception:
            partial.append(_fallback_summary(p))
    combined = " ".join(partial)
    if len(parts) > 1:
        try:
            out2 = summarizer(combined, max_length=200, min_length=80, do_sample=False)
            return out2[0]["summary_text"].strip()
        except Exception:
            return combined
    return combined

# ---------- Summarization: Ollama (LLM) ----------
def summarize_ollama(text: str, model: str = "llama3.1:8b") -> str:
    """
    Use a local Ollama model to summarize a job posting in 3–4 sentences,
    highlighting role, level, core skills, domain, and location if present.
    """
    text = clean_text(text)
    if not text:
        return ""
    try:
        import ollama
    except Exception:
        # Ollama client not installed
        return _fallback_summary(text)

    system = (
        "You are an expert technical recruiter. Summarize job postings in 3–4 "
        "concise sentences. Include role/seniority, key responsibilities, core "
        "skills/tools, domain/industry, and location/hybrid/remote if stated."
    )
    # Chunk to keep prompts reasonable for smaller models
    parts = chunk_text(text, max_chars=3000)
    summaries: List[str] = []
    for p in parts:
        resp = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": f"Summarize this job posting:\n\n{p}"},
            ],
            stream=False,
        )
        content = (resp.get("message", {}) or {}).get("content", "").strip()
        summaries.append(content or _fallback_summary(p))

    combined = " ".join(summaries).strip()
    if len(parts) > 1:
        # One more pass to compress the combined text
        resp2 = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": f"Combine and compress to 3–4 sentences:\n\n{combined}"},
            ],
            stream=False,
        )
        final = (resp2.get("message", {}) or {}).get("content", "").strip()
        return final or combined
    return combined

# ---------- Skills ----------
PatternMap = Dict[str, List[str]]

def compile_skill_patterns(skills: PatternMap) -> Dict[str, re.Pattern]:
    compiled = {}
    for canonical, variants in skills.items():
        pieces = []
        for v in variants:
            v = v.strip()
            if not v:
                continue
            if re.search(r"[\\.^$*+?{}\\[\\]|()]", v):
                pieces.append(v)
            else:
                pieces.append(rf"\b{re.escape(v)}\b")
        if pieces:
            compiled[canonical] = re.compile("(?:" + "|".join(pieces) + ")", re.IGNORECASE)
    return compiled

def extract_skills(text: str, compiled: Dict[str, re.Pattern]) -> List[Tuple[str, int]]:
    text = text or ""
    counts: List[Tuple[str, int]] = []
    for canonical, pat in compiled.items():
        hits = pat.findall(text)
        if hits:
            counts.append((canonical, len(hits)))
    counts.sort(key=lambda x: x[1], reverse=True)
    return counts

# ---------- Comparison & Export ----------
def normalize_skill_name(s: str) -> str:
    s = re.sub(r"[^a-z0-9+#/. ]+", "", s.strip().lower()).replace("  ", " ")
    return s

def parse_user_skills(blob: str) -> List[str]:
    if not blob:
        return []
    bits = re.split(r"[,\\n]", blob)
    return [normalize_skill_name(b) for b in bits if b.strip()]

def build_markdown(summary: str, top_skills: List[Tuple[str, int]], matches: List[str], gaps: List[str]) -> str:
    md = ["# Job Analysis", ""]
    if summary:
        md += ["## Summary", summary, ""]
    if top_skills:
        md.append("## Top Skills Mentioned")
        for name, cnt in top_skills:
            md.append(f"- **{name}** × {cnt}")
        md.append("")
    if matches or gaps:
        md.append("## Match to Your Profile")
        if matches:
            md.append("**Matches:** " + ", ".join(sorted(matches)))
        if gaps:
            md.append("**Gaps:** " + ", ".join(sorted(gaps)))
        md.append("")
    return "\n".join(md).strip()

def _safe_json_extract(text: str):
    """
    Try to parse JSON from a possibly-chatty LLM response.
    Returns a Python object or {}.
    """
    text = (text or "").strip()
    # Try direct parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # Fallback: find first {...} block
    import re as _re
    m = _re.search(r"\{.*\}", text, flags=_re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return {}
    return {}

def _normalize(s: str) -> str:
    # consistent skill key
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9+#/.\-\s]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s

def extract_skills_llm_ollama(text: str, model: str = "llama3.1:8b") -> dict:
    """
    Ask a local Ollama model to extract skills as JSON categories.
    Returns a dict with keys like: required, preferred, tools, languages, databases,
    frameworks, cloud, devops, ml, data, methodologies, soft_skills (each a list[str]).
    """
    text = clean_text(text)
    if not text:
        return {}

    try:
        import ollama
    except Exception:
        return {}

    schema = {
        "required": [],
        "preferred": [],
        "languages": [],
        "frameworks": [],
        "databases": [],
        "cloud": [],
        "devops": [],
        "ml": [],
        "data": [],
        "tools": [],
        "methodologies": [],
        "soft_skills": []
    }

    system = (
        "You are an expert technical recruiter. Extract SKILLS ONLY from a job posting, "
        "grouped into clear categories. Do not include responsibilities, benefits, or fluff."
    )
    user_prompt = f"""
Return ONLY valid JSON that matches this schema (no markdown, no code fences):

{json.dumps(schema, indent=2)}

Rules:
- Populate lists with unique skill/tech keywords only (e.g., "Python", "React", "AWS", "Kubernetes", "PostgreSQL").
- Put must-have items in "required" and nice-to-have items in "preferred" when indicated.
- Use short, canonical names (avoid versions unless crucial).
- If a category has no items, return an empty list.

Job posting:
{text}
""".strip()

    resp = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_prompt},
        ],
        stream=False,
    )
    content = (resp.get("message", {}) or {}).get("content", "")
    parsed = _safe_json_extract(content)
    if not isinstance(parsed, dict):
        return {}
    # Normalize strings and dedupe
    for k, v in list(parsed.items()):
        if isinstance(v, list):
            norm = list({ _normalize(x) for x in v if isinstance(x, str) and x.strip() })
            parsed[k] = sorted(norm)
    return parsed

def _flatten_llm_skills(llm_dict: dict) -> Set[str]:
    bag: Set[str] = set()
    for k, v in (llm_dict or {}).items():
        if isinstance(v, list):
            for item in v:
                if isinstance(item, str):
                    bag.add(_normalize(item))
    return bag

def merge_and_rank_skills(dict_hits: list[tuple[str,int]], llm_dict: dict) -> list[tuple[str, float, str]]:
    """
    Combine dictionary frequency with LLM categories to create a single ranked list.
    Scoring:
      - base = dictionary count (0 if absent)
      - +2 if in 'required'
      - +1 if in 'preferred'
      - +0.5 for each of these categories if present: languages, frameworks, databases, cloud, devops, ml, data, tools, methodologies
      - soft_skills are not boosted (optional to include)
    Returns a list of (skill, score, source) sorted by score desc.
    """
    # Map dict hits
    freq = { _normalize(name): cnt for (name, cnt) in dict_hits }
    # Build category weights
    cat_weights = {
        "required": 2.0,
        "preferred": 1.0,
        "languages": 0.5,
        "frameworks": 0.5,
        "databases": 0.5,
        "cloud": 0.5,
        "devops": 0.5,
        "ml": 0.5,
        "data": 0.5,
        "tools": 0.5,
        "methodologies": 0.5,
        # "soft_skills": 0.0,  # usually not part of hard-skill ranking
    }

    # Collect all skill names
    names: Set[str] = set(freq.keys()) | _flatten_llm_skills(llm_dict)

    rows: list[tuple[str, float, str]] = []
    for name in names:
        score = float(freq.get(name, 0))
        src = []
        # boost per categories
        for cat, w in cat_weights.items():
            if isinstance(llm_dict.get(cat), list) and name in { _normalize(x) for x in llm_dict.get(cat, []) }:
                score += w
                src.append(cat)
        if not src and name in freq:
            src.append("dict")
        rows.append((name, score, ", ".join(src) if src else "llm"))
    rows.sort(key=lambda x: x[1], reverse=True)
    return rows

