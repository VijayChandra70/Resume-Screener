import re
import streamlit as st
import pandas as pd
from pypdf import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Resume Screener", page_icon="📄", layout="wide")

# ---------- Skill dictionary (edit/extend as you like) ----------
SKILLS = [
    "python", "java", "javascript", "c++", "c#", "sql", "mysql", "postgresql",
    "mongodb", "node.js", "express.js", "next.js", "django", "flask", "fastapi",
    "spring boot", "html", "css", "rest api", "jwt", "git", "github", "docker",
    "kubernetes", "aws", "azure", "gcp", "jenkins", "terraform", "linux",
    "pandas", "numpy", "matplotlib", "seaborn", "scikit-learn", "tensorflow",
    "keras", "pytorch", "machine learning", "deep learning", "nlp",
    "data analysis", "data visualization", "power bi", "tableau", "excel",
    "statistics", "eda", "react native", "agile", "scrum", "ci/cd",
    "communication", "problem solving", "teamwork",
]

# ---------- Helpers ----------
def extract_text(file) -> str:
    name = file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(file)
        return " ".join((page.extract_text() or "") for page in reader.pages)
    if name.endswith(".docx"):
        doc = Document(file)
        return " ".join(p.text for p in doc.paragraphs)
    return file.read().decode("utf-8", errors="ignore")  # .txt

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#./\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def find_skills(text: str, skills=SKILLS) -> set:
    found = set()
    for skill in skills:
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, text):
            found.add(skill)
    return found

def score_resumes(jd_text: str, resumes: dict) -> pd.DataFrame:
    jd_clean = clean_text(jd_text)
    names = list(resumes.keys())
    clean_resumes = [clean_text(t) for t in resumes.values()]

    # TF-IDF similarity between JD and each resume
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([jd_clean] + clean_resumes)
    similarities = cosine_similarity(matrix[0:1], matrix[1:])[0]

    # Skill match
    jd_skills = find_skills(jd_clean)
    rows = []
    for name, text, sim in zip(names, clean_resumes, similarities):
        resume_skills = find_skills(text)
        matched = jd_skills & resume_skills
        missing = jd_skills - resume_skills
        skill_score = len(matched) / len(jd_skills) if jd_skills else 0.0
        final = 0.6 * sim + 0.4 * skill_score
        rows.append({
            "Resume": name,
            "Final Score (%)": round(final * 100, 1),
            "Text Similarity (%)": round(sim * 100, 1),
            "Skill Match (%)": round(skill_score * 100, 1),
            "Matched Skills": ", ".join(sorted(matched)) or "-",
            "Missing Skills": ", ".join(sorted(missing)) or "-",
        })
    df = pd.DataFrame(rows).sort_values("Final Score (%)", ascending=False)
    return df.reset_index(drop=True)

# ---------- UI ----------
st.title("📄 AI Resume Screener")
st.write("Upload resumes and paste a job description to see how well each resume matches.")
st.divider()

left, right = st.columns(2)

with left:
    st.subheader("1. Job Description")
    jd_text = st.text_area("Paste the job description here", height=300)

with right:
    st.subheader("2. Upload Resume(s)")
    files = st.file_uploader(
        "PDF, DOCX or TXT",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

st.divider()

if st.button("Screen Resumes", type="primary"):
    if not jd_text.strip():
        st.warning("Please paste a job description.")
    elif not files:
        st.warning("Please upload at least one resume.")
    else:
        resumes = {}
        for f in files:
            try:
                text = extract_text(f)
                if text.strip():
                    resumes[f.name] = text
                else:
                    st.warning(f"No readable text found in {f.name} (scanned PDF?).")
            except Exception as e:
                st.error(f"Could not read {f.name}: {e}")

        if resumes:
            results = score_resumes(jd_text, resumes)

            best = results.iloc[0]
            c1, c2, c3 = st.columns(3)
            c1.metric("Top Candidate", best["Resume"])
            c2.metric("Final Score", f"{best['Final Score (%)']}%")
            c3.metric("Skill Match", f"{best['Skill Match (%)']}%")

            st.subheader("Ranking")
            st.dataframe(
                results[["Resume", "Final Score (%)", "Text Similarity (%)", "Skill Match (%)"]],
                use_container_width=True,
            )
            st.bar_chart(results, x="Resume", y="Final Score (%)")

            st.subheader("Skill Details")
            for _, row in results.iterrows():
                with st.expander(f"{row['Resume']} - {row['Final Score (%)']}%"):
                    st.progress(min(int(row["Final Score (%)"]), 100))
                    st.markdown(f"**Matched skills:** {row['Matched Skills']}")
                    st.markdown(f"**Missing skills:** {row['Missing Skills']}")

            st.download_button(
                "Download results as CSV",
                results.to_csv(index=False).encode("utf-8"),
                "resume_screening_results.csv",
                "text/csv",
            )

st.divider()
st.caption("Developed using Python, Scikit-learn and Streamlit")