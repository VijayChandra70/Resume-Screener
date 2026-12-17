import re
import streamlit as st
import pandas as pd
import plotly.express as px
from pypdf import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Resume Screener", page_icon="📄", layout="wide")

# ---------------- Skill dictionary (edit / extend freely) ----------------
SKILL_CATEGORIES = {
    "Programming Languages": ["python", "java", "javascript", "typescript", "c++", "c#", "php", "kotlin"],
    "Backend & APIs": ["node.js", "express.js", "django", "flask", "fastapi", "spring boot",
                       "rest api", "graphql", "microservices", "jwt"],
    "Frontend & Mobile": ["html", "css", "react", "next.js", "angular", "vue", "react native",
                          "tailwind", "bootstrap"],
    "Databases": ["sql", "mysql", "postgresql", "mongodb", "redis", "sqlite", "oracle"],
    "Cloud & DevOps": ["aws", "azure", "gcp", "docker", "kubernetes", "jenkins", "terraform",
                       "ci/cd", "linux", "git", "github"],
    "Data & Analytics": ["pandas", "numpy", "matplotlib", "seaborn", "data analysis",
                         "data visualization", "power bi", "tableau", "excel", "statistics", "eda"],
    "Machine Learning & AI": ["machine learning", "deep learning", "nlp", "scikit-learn",
                              "tensorflow", "keras", "pytorch", "computer vision"],
    "Soft Skills": ["communication", "problem solving", "teamwork", "leadership", "agile", "scrum"],
}

ALIASES = {
    "node.js": ["node.js", "nodejs", "node js"],
    "express.js": ["express.js", "expressjs", "express js"],
    "next.js": ["next.js", "nextjs"],
    "react": ["react", "reactjs", "react.js"],
    "rest api": ["rest api", "rest apis", "restful", "restful api"],
    "ci/cd": ["ci/cd", "cicd", "ci cd"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "machine learning": ["machine learning", "ml"],
    "nlp": ["nlp", "natural language processing"],
    "problem solving": ["problem solving", "problem-solving"],
    "eda": ["eda", "exploratory data analysis"],
    "postgresql": ["postgresql", "postgres"],
    "mongodb": ["mongodb", "mongo db"],
    "data visualization": ["data visualization", "data visualisation"],
    "teamwork": ["teamwork", "team work", "collaboration"],
}

SECTIONS = {  # name: (keywords, points)
    "Summary / Objective": (["summary", "objective", "profile"], 8),
    "Education": (["education", "b.tech", "bachelor", "university", "college"], 12),
    "Experience / Internship": (["experience", "internship", "work history", "employment"], 14),
    "Projects": (["project"], 12),
    "Skills section": (["skills"], 12),
    "Certifications / Courses": (["certification", "certificate", "course"], 6),
    "Achievements": (["achievement", "award", "accomplishment"], 4),
}

ACTION_VERBS = ["developed", "built", "designed", "implemented", "created", "led", "managed",
                "optimized", "deployed", "integrated", "automated", "analyzed", "improved",
                "reduced", "increased", "delivered", "collaborated", "engineered", "launched",
                "tested", "achieved", "established"]

STATUS_LABEL = {"Strong": "🟢 Strong", "Moderate": "🟡 Moderate", "Weak": "🔴 Weak"}
STATUS_COLOR = {"Strong": "#2ecc71", "Moderate": "#f1c40f", "Weak": "#e74c3c"}


# ---------------- Text helpers ----------------
def extract_text(file) -> str:
    name = file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(file)
        return " ".join((page.extract_text() or "") for page in reader.pages)
    if name.endswith(".docx"):
        return " ".join(p.text for p in Document(file).paragraphs)
    return file.read().decode("utf-8", errors="ignore")


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#./\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def skill_present(text: str, skill: str) -> bool:
    # "react native" should not count as plain "react"
    t = text.replace("react native", " ") if skill == "react" else text
    for alias in ALIASES.get(skill, [skill]):
        pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
        if re.search(pattern, t):
            return True
    return False


def status_for(score: float) -> str:
    if score >= 70:
        return "Strong"
    if score >= 40:
        return "Moderate"
    return "Weak"


def verdict_for(score: float) -> str:
    if score >= 75:
        return "Excellent match"
    if score >= 55:
        return "Good match"
    if score >= 35:
        return "Partial match"
    return "Weak match"


# ---------------- Resume quality analysis ----------------
def analyze_quality(raw_text: str) -> dict:
    text = raw_text.lower()
    clean = clean_text(raw_text)
    words = len(raw_text.split())

    sections = {name: any(k in text for k in kws) for name, (kws, _) in SECTIONS.items()}
    phone_re = r"\+?\d[\d\s-]{8,}\d"
    contact = {
        "Email": bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", raw_text)),
        "Phone": bool(re.search(phone_re, raw_text)),
        "LinkedIn": "linkedin" in text,
        "GitHub": "github" in text,
    }

    stripped = re.sub(phone_re, " ", raw_text)
    stripped = re.sub(r"\b(19|20)\d{2}\b", " ", stripped)
    numbers = re.findall(
        r"(?<![\d.])\d+(?:\.\d+)?\s?%|(?<![\d.])\d+\+|(?<![\d.])\d{2,}(?!\d|\.\d)", stripped
    )
    verbs_found = [v for v in ACTION_VERBS if re.search(r"\b" + v + r"\b", clean)]

    score = 0
    score += sum(pts for name, (_, pts) in SECTIONS.items() if sections[name])
    score += (8 if contact["Email"] else 0) + (4 if contact["Phone"] else 0)
    score += (4 if contact["LinkedIn"] else 0) + (4 if contact["GitHub"] else 0)
    score += min(len(numbers), 3) / 3 * 5
    score += min(len(verbs_found), 5) / 5 * 4
    score += 3 if 250 <= words <= 900 else (1 if 150 <= words <= 1200 else 0)

    return {
        "score": round(score, 1),
        "sections": sections,
        "contact": contact,
        "numbers": len(numbers),
        "verbs": verbs_found,
        "words": words,
    }


# ---------------- Full analysis of one resume ----------------
def analyze_resume(name, raw_text, jd_clean, sim):
    clean = clean_text(raw_text)
    cat_rows, total_req, total_match = [], 0, 0

    for cat, skills in SKILL_CATEGORIES.items():
        required = [s for s in skills if skill_present(jd_clean, s)]
        if not required:
            continue
        matched = [s for s in required if skill_present(clean, s)]
        missing = [s for s in required if s not in matched]
        score = len(matched) / len(required) * 100
        total_req += len(required)
        total_match += len(matched)
        cat_rows.append({
            "Category": cat, "Required": len(required), "Matched": len(matched),
            "Score (%)": round(score, 1), "Status": status_for(score),
            "matched_list": matched, "missing_list": missing,
        })

    extra = sorted({s for skills in SKILL_CATEGORIES.values() for s in skills
                    if skill_present(clean, s) and not skill_present(jd_clean, s)})

    sim_scaled = min(sim / 0.5, 1.0) * 100          # TF-IDF scores are naturally low
    skill_pct = total_match / total_req * 100 if total_req else sim_scaled
    q = analyze_quality(raw_text)
    final = 0.45 * skill_pct + 0.25 * sim_scaled + 0.30 * q["score"]

    strengths, weaknesses, actions = [], [], []

    for r in cat_rows:
        if r["Status"] == "Strong":
            strengths.append(f"**{r['Category']}**: {r['Matched']}/{r['Required']} required skills "
                             f"({', '.join(r['matched_list'])})")
        elif r["Status"] == "Weak":
            weaknesses.append(f"**{r['Category']}**: only {r['Matched']}/{r['Required']} required skills")
            actions.append(("High", f"Strengthen **{r['Category']}**. Missing: {', '.join(r['missing_list'])}. "
                                    "Learn them, or add them if you already know them."))
        else:
            actions.append(("Medium", f"Improve **{r['Category']}**. Missing: {', '.join(r['missing_list'])}."))

    missing_sections = [n for n, ok in q["sections"].items() if not ok]
    if len(missing_sections) <= 1:
        strengths.append("Well-structured resume with all key sections present")
    for n in missing_sections:
        weaknesses.append(f"No clear **{n}** section")
        pri = "High" if n in ("Projects", "Skills section", "Experience / Internship", "Education") else "Low"
        actions.append((pri, f"Add a clearly labelled **{n}** section."))

    for k, ok in q["contact"].items():
        if not ok:
            weaknesses.append(f"**{k}** not found in contact details")
            actions.append(("Medium" if k in ("Email", "GitHub") else "Low", f"Add your {k}."))
    if q["contact"]["GitHub"]:
        strengths.append("GitHub profile included")

    if q["numbers"] >= 3:
        strengths.append(f"Uses numbers/metrics to show impact ({q['numbers']} found)")
    else:
        weaknesses.append("Few measurable results (numbers, %, scale)")
        actions.append(("High", "Quantify your work, e.g. 'reduced API response time by 30%' "
                                "or 'handled 500+ records'."))

    if len(q["verbs"]) >= 5:
        strengths.append("Strong action verbs used in descriptions")
    else:
        weaknesses.append("Few action verbs in project/experience descriptions")
        actions.append(("Medium", "Start bullet points with verbs such as built, designed, "
                                  "implemented, optimized, deployed."))

    if q["words"] < 250:
        weaknesses.append(f"Resume is quite short ({q['words']} words)")
        actions.append(("Medium", "Add more detail about projects, responsibilities and tools used."))
    elif q["words"] > 900:
        weaknesses.append(f"Resume is long ({q['words']} words)")
        actions.append(("Low", "Trim it down. Aim for 1-2 pages of focused content."))

    if sim_scaled < 40:
        actions.append(("Medium", "Mirror the job description's wording (where truthful) so the resume "
                                  "reads as more relevant to the role."))

    order = {"High": 0, "Medium": 1, "Low": 2}
    actions.sort(key=lambda a: order[a[0]])

    return {
        "name": name, "final": round(final, 1), "skill_pct": round(skill_pct, 1),
        "sim_pct": round(sim_scaled, 1), "quality": q["score"], "verdict": verdict_for(final),
        "cat_rows": cat_rows, "extra": extra, "q": q,
        "strengths": strengths, "weaknesses": weaknesses, "actions": actions,
        "has_jd_skills": total_req > 0,
    }


def screen(jd_text, resumes):
    jd_clean = clean_text(jd_text)
    names = list(resumes.keys())
    cleaned = [clean_text(t) for t in resumes.values()]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vec.fit_transform([jd_clean] + cleaned)
    sims = cosine_similarity(matrix[0:1], matrix[1:])[0]
    results = [analyze_resume(n, resumes[n], jd_clean, s) for n, s in zip(names, sims)]
    return sorted(results, key=lambda r: r["final"], reverse=True)


def build_report(r) -> str:
    L = [f"RESUME SCREENING REPORT - {r['name']}", "=" * 55,
         f"Overall score : {r['final']}%  ({r['verdict']})",
         f"Skill match   : {r['skill_pct']}%",
         f"Text relevance: {r['sim_pct']}%",
         f"Resume quality: {r['quality']}%", "", "STRENGTHS"]
    L += [f"  + {s.replace('**', '')}" for s in r["strengths"]] or ["  (none)"]
    L += ["", "WEAK AREAS"]
    L += [f"  - {s.replace('**', '')}" for s in r["weaknesses"]] or ["  (none)"]
    L += ["", "ACTION PLAN"]
    L += [f"  [{p}] {t.replace('**', '')}" for p, t in r["actions"]] or ["  (none)"]
    return "\n".join(L)


# ---------------- UI ----------------
st.title("📄 AI Resume Screener")
st.write("Upload resumes and paste a job description to get a score, strengths, weak areas and an improvement plan.")
st.divider()

left, right = st.columns(2)
with left:
    st.subheader("1. Job Description")
    jd_text = st.text_area("Paste the job description here", height=300)
with right:
    st.subheader("2. Upload Resume(s)")
    files = st.file_uploader("PDF, DOCX or TXT", type=["pdf", "docx", "txt"], accept_multiple_files=True)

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
                    st.warning(f"No readable text in {f.name} (scanned PDF?).")
            except Exception as e:
                st.error(f"Could not read {f.name}: {e}")
        if resumes:
            st.session_state["results"] = screen(jd_text, resumes)

# ---------------- Results (kept in session_state so widgets don't reset them) ----------------
results = st.session_state.get("results")
if results:
    st.divider()
    st.header("Results")

    if not results[0]["has_jd_skills"]:
        st.info("No known skills were detected in the job description, so the skill score falls back "
                "to text relevance. Add more skill keywords to the SKILLS list if needed.")

    summary = pd.DataFrame([{
        "Resume": r["name"], "Overall (%)": r["final"], "Verdict": r["verdict"],
        "Skill Match (%)": r["skill_pct"], "Relevance (%)": r["sim_pct"], "Resume Quality (%)": r["quality"],
    } for r in results])
    st.subheader("Ranking")
    st.dataframe(summary, use_container_width=True, hide_index=True)
    if len(results) > 1:
        st.bar_chart(summary, x="Resume", y="Overall (%)")

    st.subheader("Detailed Report")
    chosen = st.selectbox("Select a resume", [r["name"] for r in results])
    r = next(x for x in results if x["name"] == chosen)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Overall Score", f"{r['final']}%", r["verdict"], delta_color="off")
    m2.metric("Skill Match", f"{r['skill_pct']}%")
    m3.metric("Relevance to JD", f"{r['sim_pct']}%")
    m4.metric("Resume Quality", f"{r['quality']}%")

    tab1, tab2, tab3, tab4 = st.tabs(["✅ Strengths & Weaknesses", "🧩 Skills Analysis",
                                      "📋 Resume Quality", "🚀 Action Plan"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("💪 Strengths")
            if r["strengths"]:
                for s in r["strengths"]:
                    st.markdown(f"- {s}")
            else:
                st.write("No clear strengths found for this job description.")
        with c2:
            st.subheader("⚠️ Weak Areas")
            if r["weaknesses"]:
                for w in r["weaknesses"]:
                    st.markdown(f"- {w}")
            else:
                st.write("No major weaknesses found. 🎉")

    with tab2:
        if r["cat_rows"]:
            df = pd.DataFrame(r["cat_rows"])
            df["Status "] = df["Status"].map(STATUS_LABEL)
            chart = px.bar(df, x="Score (%)", y="Category", orientation="h", color="Status",
                           color_discrete_map=STATUS_COLOR, range_x=[0, 100], text="Score (%)")
            chart.update_layout(height=60 * len(df) + 120, yaxis_title=None, legend_title=None)
            st.plotly_chart(chart, use_container_width=True)
            for row in r["cat_rows"]:
                with st.expander(f"{STATUS_LABEL[row['Status']]}  |  {row['Category']}  "
                                 f"({row['Matched']}/{row['Required']})"):
                    st.markdown(f"**✅ Matched:** {', '.join(row['matched_list']) or '-'}")
                    st.markdown(f"**❌ Missing:** {', '.join(row['missing_list']) or '-'}")
        else:
            st.write("No recognised skills were found in the job description.")
        if r["extra"]:
            st.markdown(f"**➕ Extra skills in the resume (not asked for in the JD):** {', '.join(r['extra'])}")

    with tab3:
        q = r["q"]
        a, b = st.columns(2)
        with a:
            st.markdown("**Sections**")
            st.dataframe(pd.DataFrame(
                [{"Section": n, "Status": "✅ Found" if ok else "❌ Missing"} for n, ok in q["sections"].items()]
            ), hide_index=True, use_container_width=True)
        with b:
            st.markdown("**Contact details**")
            st.dataframe(pd.DataFrame(
                [{"Item": n, "Status": "✅ Found" if ok else "❌ Missing"} for n, ok in q["contact"].items()]
            ), hide_index=True, use_container_width=True)
        st.markdown(f"- **Word count:** {q['words']} (ideal: about 250-900)")
        st.markdown(f"- **Numbers / metrics found:** {q['numbers']} (aim for 3+)")
        st.markdown(f"- **Action verbs used:** {', '.join(q['verbs']) or 'none'}")

    with tab4:
        if r["actions"]:
            icon = {"High": "🔴 High", "Medium": "🟡 Medium", "Low": "🟢 Low"}
            for pri, text in r["actions"]:
                st.markdown(f"- **{icon[pri]}** - {text}")
        else:
            st.success("This resume already matches the job description well.")

    st.download_button("Download this report (.txt)", build_report(r),
                       file_name=f"report_{r['name']}.txt")

st.divider()
st.caption("Developed using Python, Scikit-learn and Streamlit")