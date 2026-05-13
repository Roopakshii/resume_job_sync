"""
utils/matcher.py
================
ML core: TF-IDF vectorization + Cosine Similarity matching engine.

Architecture
────────────
                 ┌─────────────┐
  Resume text ──▶│  preprocess │──▶ cleaned_resume
                 └─────────────┘
                 ┌─────────────┐
  JD text ──────▶│  preprocess │──▶ cleaned_jd
                 └─────────────┘
                         │
              ┌───────────────────┐
              │  TfidfVectorizer  │
              │  fit_transform()  │
              └───────────────────┘
                         │
              ┌───────────────────┐
              │  cosine_similarity│
              │  (resume vs JD)   │
              └───────────────────┘
                         │
                   match_score (%)

TF-IDF
──────
Term Frequency–Inverse Document Frequency weights each word by:
  TF  = how often the word appears in the document
  IDF = log(total_docs / docs_containing_word)
Result: rare-but-relevant words score higher than common fillers.

Cosine Similarity
─────────────────
Measures the angle between two TF-IDF vectors.
  cos(θ) = (A · B) / (||A|| × ||B||)
  1.0 → identical direction (perfect match)
  0.0 → orthogonal (no overlap at all)
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils.nlp_processor import preprocess, extract_keyword_set

# ── Skill taxonomy ─────────────────────────────────────────────────────────
# Curated list of technical & soft skills for gap analysis.
# The matcher checks which of these appear in the JD but not the resume.

TECH_SKILLS: set[str] = {
    # Programming languages
    "python", "java", "javascript", "typescript", "c", "cpp", "csharp",
    "go", "rust", "swift", "kotlin", "scala", "ruby", "php", "matlab",
    "r", "perl", "dart", "bash", "shell",
    # Web / frontend
    "react", "angular", "vue", "nextjs", "html", "css", "sass", "tailwind",
    "webpack", "graphql", "rest", "api", "redux", "jquery",
    # Backend / infra
    "nodejs", "django", "flask", "fastapi", "spring", "express",
    "docker", "kubernetes", "terraform", "ansible", "nginx", "linux",
    # Cloud
    "aws", "azure", "gcp", "lambda", "s3", "ec2", "firebase", "heroku",
    # Databases
    "sql", "mysql", "postgresql", "mongodb", "redis", "elasticsearch",
    "cassandra", "dynamodb", "sqlite", "oracle", "neo4j",
    # ML / AI / Data
    "machine learning", "deep learning", "nlp", "computer vision",
    "tensorflow", "pytorch", "keras", "scikit", "sklearn", "pandas",
    "numpy", "matplotlib", "seaborn", "spark", "hadoop", "airflow",
    "mlflow", "huggingface", "transformers", "bert", "gpt", "llm",
    "data analysis", "statistics", "a/b testing", "feature engineering",
    "model deployment", "mlops",
    # DevOps / tooling
    "git", "github", "gitlab", "ci/cd", "jenkins", "jira", "agile",
    "scrum", "devops", "microservices",
    # Soft skills (key ones)
    "communication", "leadership", "teamwork", "problem solving",
    "analytical", "management", "collaboration", "presentation",
}


def compute_match(resume_text: str, jd_text: str) -> dict:
    """
    Core matching function. Returns a results dict consumed by the UI.

    Parameters
    ----------
    resume_text : str  Raw extracted resume text.
    jd_text     : str  Raw job description text.

    Returns
    -------
    dict with keys:
        score           float  0-100 match percentage
        score_label     str    "Excellent / Good / Fair / Low"
        score_color     str    hex color for the gauge
        resume_tokens   list   processed resume keywords
        jd_tokens       list   processed JD keywords
        missing_skills  list   important skills in JD but absent from resume
        common_skills   list   skills present in both (strengths)
        suggestions     list   improvement tip strings
        ats_tips        list   ATS-specific optimisation tips
        resume_word_count int
        jd_word_count   int
    """

    # ── 1. Preprocess both texts ───────────────────────────────────────────
    resume_tokens, cleaned_resume = preprocess(resume_text)
    jd_tokens,     cleaned_jd     = preprocess(jd_text)

    resume_kw_set = set(resume_tokens)
    jd_kw_set     = set(jd_tokens)

    # ── 2. TF-IDF vectorization ────────────────────────────────────────────
    # ngram_range=(1,2) captures both single words and bigrams like
    # "machine learning", "data analysis", "project management".
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,        # replace raw TF with 1 + log(TF) to dampen
    )

    try:
        tfidf_matrix = vectorizer.fit_transform([cleaned_resume, cleaned_jd])
    except ValueError:
        # Both texts are empty / all-stopwords — return zero match
        return _zero_result()

    # ── 3. Cosine similarity ───────────────────────────────────────────────
    raw_score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    score = round(float(raw_score) * 100, 1)

    # ── 4. Skill-gap analysis ──────────────────────────────────────────────
    # We check which curated skills appear in the JD (after preprocessing)
    # but are absent from the resume keyword set.

    jd_raw_lower    = jd_text.lower()
    resume_raw_lower = resume_text.lower()

    jd_skills_present     = {s for s in TECH_SKILLS if s in jd_raw_lower}
    resume_skills_present = {s for s in TECH_SKILLS if s in resume_raw_lower}

    missing_skills = sorted(jd_skills_present - resume_skills_present)
    common_skills  = sorted(jd_skills_present & resume_skills_present)

    # Also surface high-TF-IDF JD words not found in resume (beyond taxonomy)
    feature_names = vectorizer.get_feature_names_out()
    jd_vector     = tfidf_matrix[1].toarray()[0]
    top_jd_idx    = np.argsort(jd_vector)[::-1][:30]
    top_jd_terms  = [feature_names[i] for i in top_jd_idx if jd_vector[i] > 0]

    extra_gaps = [
        t for t in top_jd_terms
        if t not in resume_kw_set and t not in missing_skills
    ][:10]

    # ── 5. Score label + colour ────────────────────────────────────────────
    if score >= 75:
        label, color = "Excellent Match", "#00d4aa"
    elif score >= 55:
        label, color = "Good Match",      "#4fc3f7"
    elif score >= 35:
        label, color = "Fair Match",      "#ffb74d"
    else:
        label, color = "Low Match",       "#ef5350"

    # ── 6. Actionable suggestions ─────────────────────────────────────────
    suggestions = _generate_suggestions(score, missing_skills, extra_gaps, resume_text)
    ats_tips    = _generate_ats_tips(resume_text, missing_skills)

    return {
        "score":            score,
        "score_label":      label,
        "score_color":      color,
        "resume_tokens":    resume_tokens,
        "jd_tokens":        jd_tokens,
        "missing_skills":   missing_skills,
        "extra_gaps":       extra_gaps,
        "common_skills":    common_skills,
        "suggestions":      suggestions,
        "ats_tips":         ats_tips,
        "resume_word_count": len(resume_text.split()),
        "jd_word_count":     len(jd_text.split()),
        "top_jd_terms":      top_jd_terms[:15],
    }


# ── Helper functions ──────────────────────────────────────────────────────────

def _zero_result() -> dict:
    return {
        "score": 0, "score_label": "No Data", "score_color": "#555",
        "resume_tokens": [], "jd_tokens": [], "missing_skills": [],
        "extra_gaps": [], "common_skills": [], "suggestions": [],
        "ats_tips": [], "resume_word_count": 0, "jd_word_count": 0,
        "top_jd_terms": [],
    }


def _generate_suggestions(
    score: float,
    missing_skills: list[str],
    extra_gaps: list[str],
    resume_text: str,
) -> list[str]:
    tips: list[str] = []

    if score < 40:
        tips.append(
            "📋 Your resume has low alignment with this job. Consider a targeted rewrite "
            "that mirrors the job description's language and priorities."
        )
    elif score < 60:
        tips.append(
            "✏️ Moderate alignment detected. Strengthen your resume by incorporating "
            "more keywords and quantified achievements from the JD."
        )
    else:
        tips.append(
            "✅ Strong alignment! Fine-tune by adding specific metrics and project outcomes "
            "that directly reflect the job requirements."
        )

    if missing_skills:
        top_missing = ", ".join(missing_skills[:5])
        tips.append(
            f"🎯 Priority skill gaps to address: **{top_missing}**. "
            "Add these to your skills section if you have even basic exposure to them."
        )

    if extra_gaps:
        tips.append(
            f"🔍 High-weight JD terms not found in your resume: "
            f"*{', '.join(extra_gaps[:6])}*. "
            "Weave these naturally into your experience bullets."
        )

    if "quantif" not in resume_text.lower() and not any(
        c.isdigit() for c in resume_text
    ):
        tips.append(
            "📊 Add quantified achievements (e.g., 'Reduced API latency by 40%', "
            "'Led a team of 6') — recruiters and ATS systems reward measurable impact."
        )

    if len(resume_text.split()) < 300:
        tips.append(
            "📄 Your resume appears thin (< 300 words). Expand your experience bullets "
            "with technical context and project outcomes."
        )

    if "github" not in resume_text.lower() and "portfolio" not in resume_text.lower():
        tips.append(
            "🔗 Add links to GitHub, a portfolio, or live projects. "
            "Hiring managers for technical roles almost always check them."
        )

    return tips


def _generate_ats_tips(resume_text: str, missing_skills: list[str]) -> list[str]:
    ats: list[str] = []

    ats.append(
        "📁 Save your resume as a clean, single-column PDF — "
        "multi-column layouts often confuse ATS parsers."
    )
    ats.append(
        "🔤 Use standard section headings: 'Work Experience', 'Education', 'Skills', "
        "'Projects'. Avoid creative labels like 'My Journey'."
    )

    if missing_skills:
        ats.append(
            f"🏷️ ATS keyword injection: naturally include "
            f"'{missing_skills[0]}'" +
            (f" and '{missing_skills[1]}'" if len(missing_skills) > 1 else "") +
            " in your experience bullets — don't just list them in skills."
        )

    ats.append(
        "📝 Mirror the exact phrasing from the job description. "
        "If the JD says 'RESTful API development', use that phrase, not 'REST APIs'."
    )
    ats.append(
        "🚫 Avoid tables, text boxes, headers/footers, and images — "
        "ATS systems frequently skip or misread them."
    )
    ats.append(
        "📏 Keep font size 10–12pt, use common fonts (Calibri, Arial, Times New Roman), "
        "and maintain clear whitespace for human reviewers post-ATS."
    )

    return ats
