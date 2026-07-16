import os
import re
from typing import List, Dict, Any

import pandas as pd
import streamlit as st
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import PyPDF2
from docx import Document

# ---------------------------
# Load NLP model & skills
# ---------------------------

@st.cache_resource
def load_nlp_model():
    return spacy.load("en_core_web_sm")

@st.cache_resource
def load_skills() -> set:
    # This reads skills.csv
    df = pd.read_csv("skills.csv")
    skills = set(df["skill"].dropna().astype(str).str.strip().str.lower())
    return skills

nlp = load_nlp_model()
VALID_SKILLS = load_skills()

# ---------------------------
# Text extraction from PDF / DOCX
# ---------------------------

def extract_text_from_pdf(file_bytes: bytes) -> str:
    import io
    reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)
    return "\n".join(text_parts)

def extract_text_from_docx(file_bytes: bytes) -> str:
    import io
    doc = Document(io.BytesIO(file_bytes))
    paras = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paras)

def extract_text_from_file(file) -> str:
    name = file.name.lower()
    data = file.read()
    if name.endswith(".pdf"):
        return extract_text_from_pdf(data)
    elif name.endswith(".docx"):
        return extract_text_from_docx(data)
    else:
        # Fallback: try to read as plain text
        try:
            return data.decode("utf-8", errors="ignore")
        except Exception:
            return ""

# ---------------------------
# Extract skills using NLP
# ---------------------------

def extract_skills_from_text(text: str) -> List[str]:
    if not text.strip():
        return []

    doc = nlp(text.lower())
    found_skills = set()

    # 1. Match single words with our skills list
    for token in doc:
        tok = token.text.strip()
        if tok in VALID_SKILLS:
            found_skills.add(tok)

    # 2. Match multi-word skills (like "machine learning")
    clean_text = re.sub(r"[^a-z0-9+\#\. ]", " ", text.lower())
    words = clean_text.split()

    max_skill_len = max((len(s.split()) for s in VALID_SKILLS), default=1)

    for n in range(1, max_skill_len + 1):
        for i in range(len(words) - n + 1):
            phrase = " ".join(words[i:i+n])
            if phrase in VALID_SKILLS:
                found_skills.add(phrase)

    # Return skills in a nice order
    result = []
    for skill in sorted(found_skills):
        for vs in VALID_SKILLS:
            if vs == skill:
                result.append(vs)
                break
        else:
            result.append(skill)

    return result

# Optional: basic info like email, phone, name
def extract_basic_entities(text: str) -> Dict[str, Any]:
    entities = {"name": "", "email": "", "phone": ""}

    # Email
    email_match = re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9.-]+", text)
    if email_match:
        entities["email"] = email_match.group(0)

    # Phone (simple pattern)
    phone_match = re.search(r"\+?\d[\d\s\-\(\)]{7,}\d", text)
    if phone_match:
        entities["phone"] = phone_match.group(0).strip()

    # Name: first PERSON found by spaCy
    doc = nlp(text)
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            entities["name"] = ent.text
            break

    return entities

# ---------------------------
# Match resume with job description (TF-IDF + cosine)
# ---------------------------

def compute_match_scores(resume_texts: List[str], job_description: str):
    if not resume_texts or not job_description.strip():
        return []

    documents = [job_description] + resume_texts

    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
    tfidf = vectorizer.fit_transform(documents)

    job_vec = tfidf[0:1]       # first is job description
    resume_vecs = tfidf[1:]    # rest are resumes

    similarities = cosine_similarity(job_vec, resume_vecs).flatten()
    scores = [float(s * 100) for s in similarities]  # as percentage
    return scores

# ---------------------------
# Streamlit App (UI)
# ---------------------------

st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="🤖",
)

st.title("🤖 AI Resume Screening System")
st.markdown(
    "Upload resumes, enter a job description, and get candidates **ranked by match score**."
)

# Sidebar: job description
with st.sidebar:
    st.header("Job Description")
    job_desc = st.text_area(
        "Paste the job description here",
        height=250,
        placeholder="e.g. We are looking for a Python developer with experience in Machine Learning, NLP, Flask, SQL..."
    )

# File uploader
uploaded_files = st.file_uploader(
    "Upload resumes (PDF or DOCX)",
    type=["pdf", "docx"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info("Upload one or more resumes to start screening.")
    st.stop()

if not job_desc or not job_desc.strip():
    st.warning("Please enter a job description in the sidebar.")
    st.stop()

# Process resumes
st.subheader("Processing resumes...")

resume_data = []

for file in uploaded_files:
    text = extract_text_from_file(file)
    if not text.strip():
        st.warning(f"Could not extract text from `{file.name}`. Skipping.")
        continue

    skills = extract_skills_from_text(text)
    entities = extract_basic_entities(text)
    resume_data.append({
        "file_name": file.name,
        "text": text,
        "skills": skills,
        "name": entities["name"],
        "email": entities["email"],
        "phone": entities["phone"],
    })

if not resume_data:
    st.error("No valid resumes were processed.")
    st.stop()

# Compute match scores
resume_texts = [r["text"] for r in resume_data]
scores = compute_match_scores(resume_texts, job_desc)

for i, score in enumerate(scores):
    resume_data[i]["match_score"] = score

# Sort by score (best first)
resume_data_sorted = sorted(resume_data, key=lambda x: x["match_score"], reverse=True)

# Show ranked table
st.subheader("Ranked Candidates")

df = pd.DataFrame(resume_data_sorted)
df["match_score"] = df["match_score"].round(1)

display_df = df[["file_name", "name", "email", "phone", "match_score", "skills"]].copy()
display_df.columns = ["File", "Name", "Email", "Phone", "Match Score (%)", "Extracted Skills"]

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True,
)

# Show details for one candidate
st.subheader("Candidate Details")

candidate = st.selectbox(
    "Select a candidate to view details",
    options=[r["file_name"] for r in resume_data_sorted],
)

selected = next(r for r in resume_data_sorted if r["file_name"] == candidate)

st.write(f"**File:** {selected['file_name']}")
st.write(f"**Name:** {selected['name'] or 'Not detected'}")
st.write(f"**Email:** {selected['email'] or 'Not detected'}")
st.write(f"**Phone:** {selected['phone'] or 'Not detected'}")
st.write(f"**Match Score:** {selected['match_score']:.1f}%")

st.write("**Extracted Skills:**")
if selected["skills"]:
    st.write(", ".join(selected["skills"]))
else:
    st.write("No skills detected.")

with st.expander("View Extracted Resume Text"):
    st.text(selected["text"])