"""
app.py — Resume–Job Sync  🔗
============================
AI-powered Resume Matching & Skill Gap Analysis System

Run:  streamlit run app.py
"""

import streamlit as st
import time
import plotly.graph_objects as go

# Local modules
from utils.pdf_extractor import extract_text_from_pdf
from utils.matcher import compute_match
from utils.nlp_processor import clean_text

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Resume–Job Sync | AI Recruitment Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ═══════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS
# ═══════════════════════════════════════════════════════════════════════════════
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@300;400;500&family=Orbitron:wght@400;700;900&display=swap');

:root {
  --bg-deep:     #050a12;
  --bg-surface:  #0b1220;
  --bg-card:     rgba(15, 25, 45, 0.85);
  --bg-glass:    rgba(255,255,255,0.04);
  --border:      rgba(255,255,255,0.07);
  --border-glow: rgba(0, 212, 170, 0.35);
  --accent:      #00d4aa;
  --accent-blue: #4fc3f7;
  --accent-warn: #ffb74d;
  --accent-err:  #ef5350;
  --text-primary:   #e8edf5;
  --text-secondary: #8899b5;
  --text-muted:     #4a5a78;
  --font-body:  'Space Grotesk', sans-serif;
  --font-mono:  'JetBrains Mono', monospace;
  --font-brand: 'Orbitron', sans-serif;
  --radius:     12px;
  --radius-lg:  20px;
}

*, *::before, *::after { box-sizing: border-box; margin: 0; }

html, body, .stApp {
  background: var(--bg-deep) !important;
  color: var(--text-primary) !important;
  font-family: var(--font-body) !important;
}

.stApp::before {
  content: '';
  position: fixed;
  inset: 0;
  z-index: 0;
  background:
    radial-gradient(ellipse 80% 50% at 20% 20%, rgba(0,212,170,0.07) 0%, transparent 60%),
    radial-gradient(ellipse 60% 40% at 80% 80%, rgba(79,195,247,0.06) 0%, transparent 60%),
    radial-gradient(ellipse 50% 60% at 50% 50%, rgba(148,100,255,0.04) 0%, transparent 70%);
  pointer-events: none;
}

.stApp::after {
  content: '';
  position: fixed;
  inset: 0;
  z-index: 0;
  background-image:
    linear-gradient(rgba(255,255,255,0.012) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,0.012) 1px, transparent 1px);
  background-size: 48px 48px;
  pointer-events: none;
}

#MainMenu, footer, header { visibility: hidden !important; }
.stDeployButton { display: none !important; }
section[data-testid="stSidebar"] { display: none !important; }
.css-1d391kg, .block-container { padding-top: 0 !important; }
.element-container { position: relative; z-index: 1; }

.block-container {
  padding: 2rem 3rem 4rem !important;
  max-width: 1280px !important;
}

/* ── HERO ── */
.hero-wrapper {
  text-align: center;
  padding: 3.5rem 2rem 2rem;
  position: relative;
}

.hero-badge {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  background: rgba(0,212,170,0.08);
  border: 1px solid rgba(0,212,170,0.25);
  border-radius: 100px;
  padding: 6px 18px;
  font-family: var(--font-mono);
  font-size: 0.72rem;
  letter-spacing: 0.12em;
  color: var(--accent);
  text-transform: uppercase;
  margin-bottom: 1.6rem;
  animation: fadeSlideDown 0.6s ease both;
}

.hero-badge::before {
  content: '';
  width: 6px; height: 6px;
  border-radius: 50%;
  background: var(--accent);
  box-shadow: 0 0 8px var(--accent);
  animation: pulse 2s infinite;
}

@keyframes pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.4; }
}

.hero-title {
  font-family: var(--font-brand) !important;
  font-size: clamp(2.2rem, 5vw, 3.8rem) !important;
  font-weight: 900 !important;
  line-height: 1.1 !important;
  letter-spacing: -0.02em !important;
  background: linear-gradient(135deg, #e8edf5 0%, #00d4aa 50%, #4fc3f7 100%) !important;
  -webkit-background-clip: text !important;
  -webkit-text-fill-color: transparent !important;
  background-clip: text !important;
  margin-bottom: 1rem !important;
  animation: fadeSlideDown 0.8s 0.1s ease both;
}

.hero-sub {
  font-size: 1.05rem;
  color: var(--text-secondary);
  max-width: 520px;
  margin: 0 auto;
  line-height: 1.65;
  animation: fadeSlideDown 0.8s 0.2s ease both;
}

.hero-divider {
  height: 1px;
  background: linear-gradient(90deg, transparent, var(--border), transparent);
  margin: 2.5rem 0;
}

@keyframes fadeSlideDown {
  from { opacity: 0; transform: translateY(-18px); }
  to   { opacity: 1; transform: translateY(0); }
}

/* ── GLASS CARDS ── */
.glass-card {
  background: var(--bg-card);
  backdrop-filter: blur(20px);
  -webkit-backdrop-filter: blur(20px);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 1.8rem 2rem;
  margin-bottom: 1.2rem;
  transition: border-color 0.3s, box-shadow 0.3s;
  position: relative;
  overflow: hidden;
}

.glass-card::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 1px;
  background: linear-gradient(90deg, transparent, rgba(0,212,170,0.4), transparent);
}

.glass-card:hover {
  border-color: var(--border-glow);
  box-shadow: 0 0 40px rgba(0,212,170,0.05), 0 8px 32px rgba(0,0,0,0.3);
}

.card-label {
  font-family: var(--font-mono);
  font-size: 0.68rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--accent);
  margin-bottom: 0.9rem;
  display: flex;
  align-items: center;
  gap: 8px;
}

.card-label::before {
  content: '';
  width: 18px; height: 1px;
  background: var(--accent);
}

.card-title {
  font-size: 1.2rem;
  font-weight: 600;
  color: var(--text-primary);
  margin-bottom: 0.4rem;
}

.card-desc {
  font-size: 0.88rem;
  color: var(--text-secondary);
  line-height: 1.55;
}

/* ── SECTION HEADERS ── */
.section-header {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 1.4rem;
  margin-top: 0.5rem;
}

.section-header h2 {
  font-family: var(--font-brand) !important;
  font-size: 1.15rem !important;
  font-weight: 700 !important;
  letter-spacing: 0.05em !important;
  color: var(--text-primary) !important;
}

.section-icon {
  width: 36px; height: 36px;
  border-radius: 8px;
  background: rgba(0,212,170,0.1);
  border: 1px solid rgba(0,212,170,0.2);
  display: flex; align-items: center; justify-content: center;
  font-size: 1rem;
}

/* ── STREAMLIT INPUT OVERRIDES ── */
[data-testid="stFileUploader"] {
  background: var(--bg-glass) !important;
  border: 1.5px dashed rgba(0,212,170,0.3) !important;
  border-radius: var(--radius) !important;
  padding: 1.2rem !important;
  transition: border-color 0.3s !important;
}

[data-testid="stFileUploader"]:hover {
  border-color: rgba(0,212,170,0.6) !important;
  background: rgba(0,212,170,0.04) !important;
}

[data-testid="stFileUploader"] > div {
  color: var(--text-secondary) !important;
}

[data-testid="stTextArea"] textarea {
  background: rgba(11,18,32,0.9) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  color: var(--text-primary) !important;
  font-family: var(--font-mono) !important;
  font-size: 0.83rem !important;
  line-height: 1.6 !important;
  transition: border-color 0.3s !important;
  resize: vertical !important;
}

[data-testid="stTextArea"] textarea:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 3px rgba(0,212,170,0.12) !important;
  outline: none !important;
}

[data-testid="stTextArea"] label,
[data-testid="stFileUploader"] label {
  color: var(--text-secondary) !important;
  font-size: 0.82rem !important;
  font-family: var(--font-mono) !important;
  letter-spacing: 0.05em !important;
}

/* ── ANALYZE BUTTON ── */
div[data-testid="stButton"] > button {
  background: linear-gradient(135deg, #00c49a 0%, #00d4aa 50%, #4fc3f7 100%) !important;
  color: #050a12 !important;
  font-family: var(--font-brand) !important;
  font-size: 0.85rem !important;
  font-weight: 700 !important;
  letter-spacing: 0.12em !important;
  text-transform: uppercase !important;
  border: none !important;
  border-radius: var(--radius) !important;
  padding: 0.75rem 2.5rem !important;
  cursor: pointer !important;
  transition: transform 0.2s, box-shadow 0.3s !important;
  box-shadow: 0 4px 24px rgba(0,212,170,0.25) !important;
  width: 100% !important;
}

div[data-testid="stButton"] > button:hover {
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 32px rgba(0,212,170,0.4) !important;
}

div[data-testid="stButton"] > button:active {
  transform: translateY(0) !important;
}

/* ── SKILL CHIPS ── */
.chip-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 0.8rem;
}

.chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 5px 12px;
  border-radius: 100px;
  font-family: var(--font-mono);
  font-size: 0.72rem;
  font-weight: 500;
  letter-spacing: 0.04em;
  transition: transform 0.15s, box-shadow 0.15s;
  cursor: default;
}

.chip:hover {
  transform: translateY(-1px);
  box-shadow: 0 4px 12px rgba(0,0,0,0.3);
}

.chip-missing {
  background: rgba(239,83,80,0.12);
  border: 1px solid rgba(239,83,80,0.3);
  color: #ef8a89;
}

.chip-match {
  background: rgba(0,212,170,0.1);
  border: 1px solid rgba(0,212,170,0.25);
  color: var(--accent);
}

.chip-extra {
  background: rgba(255,183,77,0.1);
  border: 1px solid rgba(255,183,77,0.25);
  color: #ffb74d;
}

/* ── SUGGESTION CARDS ── */
.suggestion-item {
  background: rgba(255,255,255,0.025);
  border: 1px solid var(--border);
  border-left: 3px solid var(--accent);
  border-radius: 0 var(--radius) var(--radius) 0;
  padding: 0.85rem 1.1rem;
  margin-bottom: 0.7rem;
  font-size: 0.88rem;
  line-height: 1.6;
  color: var(--text-secondary);
  transition: background 0.2s;
  animation: slideInLeft 0.4s ease both;
}

.suggestion-item:hover {
  background: rgba(0,212,170,0.04);
}

.ats-item {
  border-left-color: var(--accent-blue);
}

@keyframes slideInLeft {
  from { opacity: 0; transform: translateX(-12px); }
  to   { opacity: 1; transform: translateX(0); }
}

/* ── METRIC MINI CARDS ── */
.mini-metric {
  background: var(--bg-glass);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1.1rem 1.3rem;
  text-align: center;
  transition: border-color 0.3s;
}

.mini-metric:hover {
  border-color: var(--border-glow);
}

.mini-metric-val {
  font-family: var(--font-brand);
  font-size: 1.8rem;
  font-weight: 700;
  color: var(--accent);
  line-height: 1;
}

.mini-metric-lbl {
  font-size: 0.7rem;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 0.1em;
  margin-top: 5px;
}

/* ── PROGRESS BAR ── */
.score-bar-wrap {
  width: 100%;
  background: rgba(255,255,255,0.06);
  border-radius: 100px;
  height: 8px;
  margin: 10px 0 4px;
  overflow: hidden;
}

.score-bar-fill {
  height: 100%;
  border-radius: 100px;
  transition: width 1.2s cubic-bezier(0.4, 0, 0.2, 1);
  background: linear-gradient(90deg, var(--accent), var(--accent-blue));
  box-shadow: 0 0 12px rgba(0,212,170,0.5);
}

/* ── LOADING ── */
.loading-text {
  text-align: center;
  font-family: var(--font-mono);
  font-size: 0.85rem;
  color: var(--accent);
  letter-spacing: 0.1em;
  animation: loadPulse 1.5s infinite;
}

@keyframes loadPulse {
  0%, 100% { opacity: 0.4; }
  50% { opacity: 1; }
}

/* ── INFO / WARN BOXES ── */
.info-box {
  background: rgba(79,195,247,0.07);
  border: 1px solid rgba(79,195,247,0.2);
  border-radius: var(--radius);
  padding: 0.9rem 1.1rem;
  font-size: 0.84rem;
  color: #a8d8f0;
  line-height: 1.55;
  margin-bottom: 1rem;
}

.warn-box {
  background: rgba(255,183,77,0.07);
  border: 1px solid rgba(255,183,77,0.2);
  border-radius: var(--radius);
  padding: 0.9rem 1.1rem;
  font-size: 0.84rem;
  color: #ffd180;
  line-height: 1.55;
  margin-bottom: 1rem;
}

/* ── FOOTER ── */
.footer-wrap {
  margin-top: 4rem;
  padding-top: 2rem;
  border-top: 1px solid var(--border);
  text-align: center;
}

.footer-stack {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 8px;
  margin-bottom: 1.2rem;
}

.footer-tag {
  background: rgba(255,255,255,0.04);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 4px 10px;
  font-family: var(--font-mono);
  font-size: 0.68rem;
  color: var(--text-muted);
  letter-spacing: 0.06em;
}

.footer-copy {
  font-size: 0.75rem;
  color: var(--text-muted);
  letter-spacing: 0.08em;
}

.stTextArea > label { display: none !important; }
</style>
"""

# ═══════════════════════════════════════════════════════════════════════════════
# SAMPLE DATA
# ═══════════════════════════════════════════════════════════════════════════════
SAMPLE_JD = """Senior Machine Learning Engineer – NLP & Conversational AI

We are looking for a Senior ML Engineer specialising in NLP to join our AI Platform team. You will design, train, and deploy large-scale language models and intelligent pipelines.

RESPONSIBILITIES
• Design and implement production-grade NLP pipelines: tokenisation, NER, text classification, semantic search
• Fine-tune transformer-based models (BERT, GPT, T5) using HuggingFace Transformers
• Build and maintain MLOps infrastructure using MLflow, Airflow, and Kubernetes
• Collaborate with data engineers to build scalable pipelines using Apache Spark
• Conduct A/B testing and statistical analysis to evaluate model performance
• Deploy models on AWS (SageMaker, Lambda, S3) and optimise for latency

REQUIRED SKILLS
• 4+ years of Machine Learning / NLP engineering
• Expert Python: NumPy, Pandas, scikit-learn, TensorFlow or PyTorch
• Deep learning frameworks: TensorFlow, PyTorch, Keras
• HuggingFace, BERT, GPT-style models, transformers
• MLOps: MLflow, Kubeflow, model versioning, monitoring
• Cloud: AWS SageMaker, EC2, S3, Lambda
• Docker, Kubernetes
• Strong SQL; MongoDB or DynamoDB
• Excellent communication and Agile / Scrum experience
"""

SAMPLE_RESUME = """ARYAN MEHTA – Software Engineer | AI/ML Enthusiast

EXPERIENCE
Software Engineer – DataVista Technologies (Jan 2022 – Present)
• Built NLP pipeline for feedback classification using scikit-learn (87% accuracy)
• Developed 4 RESTful APIs with Python Flask serving 50K+ daily requests
• Reduced PostgreSQL query time by 42% using Redis caching
• Containerized microservices with Docker; CI/CD via GitHub Actions

SKILLS: Python, JavaScript, Flask, React, scikit-learn, pandas, numpy, NLTK,
TF-IDF, PostgreSQL, MySQL, MongoDB, Redis, AWS EC2/S3/Lambda, Docker, Git, Linux

PROJECTS
• ResumeAI – TF-IDF + cosine similarity resume matcher (Streamlit + AWS EC2)
• SentimentScope – Twitter sentiment classifier, 91% accuracy, Naive Bayes

EDUCATION: B.Tech Computer Science, CGPA 8.4 | Certifications: AWS SAA, Google Data Analytics
"""


# ═══════════════════════════════════════════════════════════════════════════════
# PLOTLY GAUGE
# ═══════════════════════════════════════════════════════════════════════════════
def make_gauge(score: float, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={
            "suffix": "%",
            "font": {"size": 38, "color": color, "family": "Orbitron"},
        },
        gauge={
            "axis": {
                "range": [0, 100],
                "tickwidth": 1,
                "tickcolor": "#2a3a55",
                "tickfont": {"color": "#4a5a78", "size": 9},
            },
            "bar": {"color": color, "thickness": 0.22},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 35],   "color": "rgba(239,83,80,0.12)"},
                {"range": [35, 55],  "color": "rgba(255,183,77,0.1)"},
                {"range": [55, 75],  "color": "rgba(79,195,247,0.1)"},
                {"range": [75, 100], "color": "rgba(0,212,170,0.12)"},
            ],
            "threshold": {
                "line": {"color": color, "width": 3},
                "thickness": 0.75,
                "value": score,
            },
        },
    ))
    fig.update_layout(
        height=210,
        margin=dict(t=30, b=0, l=30, r=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Space Grotesk"},
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# PLOTLY KEYWORD BAR
# ═══════════════════════════════════════════════════════════════════════════════
def make_keyword_bar(top_terms: list, resume_tokens: set) -> go.Figure:
    colors = ["#00d4aa" if t in resume_tokens else "#ef5350" for t in top_terms]
    fig = go.Figure(go.Bar(
        y=top_terms,
        x=[1] * len(top_terms),
        orientation="h",
        marker_color=colors,
        marker_line_width=0,
        hovertemplate="%{y}<extra></extra>",
    ))
    fig.update_layout(
        height=max(200, len(top_terms) * 24),
        margin=dict(t=10, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(
            showgrid=False,
            tickfont={"color": "#8899b5", "size": 11, "family": "JetBrains Mono"},
        ),
        showlegend=False,
        bargap=0.35,
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# RENDER HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def render_chips(items: list, chip_class: str, icon: str = "") -> str:
    chips_html = "".join(
        f'<span class="chip {chip_class}">{icon + " " if icon else ""}{item}</span>'
        for item in items
    )
    return f'<div class="chip-grid">{chips_html}</div>'


def render_suggestions(items: list, extra_class: str = "") -> str:
    html = ""
    for i, tip in enumerate(items):
        delay = i * 0.07
        html += (
            f'<div class="suggestion-item {extra_class}" '
            f'style="animation-delay:{delay}s">{tip}</div>'
        )
    return html


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # ── HERO ──────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-wrapper">
      <div class="hero-badge">⚡ AI-Powered Resume Intelligence</div>
      <div class="hero-title">RESUME–JOB SYNC</div>
      <div class="hero-sub">
        Upload your resume, paste a job description,
        and get an instant match score with skill gap analysis.
      </div>
    </div>
    <div class="hero-divider"></div>
    """, unsafe_allow_html=True)

    # ── INPUT SECTION ─────────────────────────────────────────────────────────
    col_resume, col_jd = st.columns([1, 1], gap="large")

    with col_resume:
        st.markdown("""
        <div class="glass-card">
          <div class="card-label">Step 01</div>
          <div class="card-title">Upload Resume</div>
          <div class="card-desc">Upload your resume as a PDF file.</div>
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            label="Drop your resume PDF here",
            type=["pdf"],
            help="Accepts standard PDF files. Max 10 MB.",
        )

        use_sample_resume = st.checkbox(
            "📄 Use sample resume for demo",
            value=(uploaded_file is None),
        )

        if uploaded_file:
            st.markdown(
                f'<div class="info-box">✅ <b>{uploaded_file.name}</b> uploaded — '
                f'{uploaded_file.size // 1024} KB</div>',
                unsafe_allow_html=True,
            )
        elif use_sample_resume:
            st.markdown(
                '<div class="info-box">📄 Using built-in sample resume.</div>',
                unsafe_allow_html=True,
            )

    with col_jd:
        st.markdown("""
        <div class="glass-card">
          <div class="card-label">Step 02</div>
          <div class="card-title">Job Description</div>
          <div class="card-desc">Paste the full job description below.</div>
        </div>
        """, unsafe_allow_html=True)

        jd_text = st.text_area(
            label="Job Description",
            value=SAMPLE_JD,
            height=320,
            placeholder="Paste the full job description here…",
            label_visibility="collapsed",
        )

    # ── BUTTON ────────────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    btn_col = st.columns([1, 2, 1])[1]
    with btn_col:
        analyse_clicked = st.button("⚡  ANALYSE RESUME MATCH", use_container_width=True)

    # ── ANALYSIS ──────────────────────────────────────────────────────────────
    if analyse_clicked:

        resume_text = ""
        if uploaded_file is not None:
            with st.spinner(""):
                st.markdown(
                    '<div class="loading-text">⟳ Extracting text from PDF…</div>',
                    unsafe_allow_html=True,
                )
                resume_text = extract_text_from_pdf(uploaded_file.read())
                if not resume_text.strip():
                    st.markdown(
                        '<div class="warn-box">⚠️ Could not extract text from the PDF. '
                        'It may be image-based (scanned). Try a text-based PDF or use the sample.</div>',
                        unsafe_allow_html=True,
                    )
        elif use_sample_resume:
            resume_text = SAMPLE_RESUME

        if not resume_text.strip():
            st.markdown(
                '<div class="warn-box">⚠️ No resume text found. Please upload a PDF or enable the sample resume.</div>',
                unsafe_allow_html=True,
            )
            st.stop()

        if not jd_text.strip():
            st.markdown(
                '<div class="warn-box">⚠️ Job description is empty. Please paste a JD.</div>',
                unsafe_allow_html=True,
            )
            st.stop()

        with st.spinner(""):
            progress_placeholder = st.empty()
            progress_placeholder.markdown(
                '<div class="loading-text">⟳ Running analysis…</div>',
                unsafe_allow_html=True,
            )
            time.sleep(0.6)
            results = compute_match(resume_text, jd_text)
            progress_placeholder.empty()

        # ── RESULTS ───────────────────────────────────────────────────────────
        st.markdown("""
        <div class="hero-divider"></div>
        <div class="section-header">
          <div class="section-icon">🎯</div>
          <h2>ANALYSIS RESULTS</h2>
        </div>
        """, unsafe_allow_html=True)

        # Row 1: Gauge + Quick stats
        col_gauge, col_meta = st.columns([1, 1], gap="large")

        with col_gauge:
            st.markdown(f"""
            <div class="glass-card">
              <div class="card-label">Match Score</div>
              <div class="card-title" style="color:{results['score_color']};
                   font-family:var(--font-brand); font-size:1.4rem;">
                {results['score_label']}
              </div>
            """, unsafe_allow_html=True)

            st.plotly_chart(
                make_gauge(results["score"], results["score_color"]),
                use_container_width=True,
                config={"displayModeBar": False},
            )

            bar_pct = int(results["score"])
            st.markdown(f"""
              <div class="score-bar-wrap">
                <div class="score-bar-fill" style="width:{bar_pct}%;"></div>
              </div>
              <div style="text-align:right;font-family:var(--font-mono);
                   font-size:0.7rem;color:var(--text-muted);">{bar_pct}% alignment</div>
            </div>
            """, unsafe_allow_html=True)

        with col_meta:
            st.markdown('<div class="glass-card"><div class="card-label">Quick Stats</div>', unsafe_allow_html=True)

            m1, m2 = st.columns(2)
            with m1:
                st.markdown(f"""
                <div class="mini-metric">
                  <div class="mini-metric-val">{len(results['common_skills'])}</div>
                  <div class="mini-metric-lbl">Matched Skills</div>
                </div>""", unsafe_allow_html=True)
            with m2:
                st.markdown(f"""
                <div class="mini-metric">
                  <div class="mini-metric-val">{len(results['missing_skills'])}</div>
                  <div class="mini-metric-lbl">Skill Gaps</div>
                </div>""", unsafe_allow_html=True)

            m3, m4 = st.columns(2)
            with m3:
                st.markdown(f"""
                <div class="mini-metric" style="margin-top:10px">
                  <div class="mini-metric-val">{results['resume_word_count']}</div>
                  <div class="mini-metric-lbl">Resume Words</div>
                </div>""", unsafe_allow_html=True)
            with m4:
                st.markdown(f"""
                <div class="mini-metric" style="margin-top:10px">
                  <div class="mini-metric-val">{results['jd_word_count']}</div>
                  <div class="mini-metric-lbl">JD Words</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            if results["score"] >= 75:
                st.markdown('<div class="info-box">🚀 <b>Excellent!</b> Your resume is strongly aligned. Focus on your cover letter and interview prep.</div>', unsafe_allow_html=True)
            elif results["score"] >= 55:
                st.markdown('<div class="info-box">💡 <b>Good match.</b> A few targeted edits can push this significantly higher.</div>', unsafe_allow_html=True)
            elif results["score"] >= 35:
                st.markdown('<div class="warn-box">⚡ <b>Fair match.</b> Your resume needs revision to align with this role.</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="warn-box">⚠️ <b>Low match.</b> See the skill gaps and suggestions below.</div>', unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

        # Row 2: Skills matched + missing
        st.markdown("<br>", unsafe_allow_html=True)
        col_match, col_miss = st.columns([1, 1], gap="large")

        with col_match:
            st.markdown("""
            <div class="glass-card">
              <div class="card-label">✅ Skills You Have</div>
              <div class="card-desc">Present in both your resume and the job description.</div>
            """, unsafe_allow_html=True)
            if results["common_skills"]:
                st.markdown(render_chips(results["common_skills"], "chip-match", "✓"), unsafe_allow_html=True)
            else:
                st.markdown('<div class="card-desc" style="margin-top:0.8rem">No direct skill matches detected.</div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_miss:
            st.markdown("""
            <div class="glass-card">
              <div class="card-label">❌ Skill Gaps</div>
              <div class="card-desc">Required by the JD but absent from your resume.</div>
            """, unsafe_allow_html=True)
            if results["missing_skills"]:
                st.markdown(render_chips(results["missing_skills"], "chip-missing", "✗"), unsafe_allow_html=True)
            else:
                st.markdown('<div class="card-desc" style="margin-top:0.8rem; color:var(--accent)">🎉 No critical skill gaps found!</div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # Row 3: Extra gaps + keyword chart
        if results["extra_gaps"] or results["top_jd_terms"]:
            st.markdown("<br>", unsafe_allow_html=True)
            col_extra, col_chart = st.columns([1, 1], gap="large")

            with col_extra:
                st.markdown("""
                <div class="glass-card">
                  <div class="card-label">⚠️ Keywords Missing</div>
                  <div class="card-desc">High-weight JD terms not found in your resume.</div>
                """, unsafe_allow_html=True)
                if results["extra_gaps"]:
                    st.markdown(render_chips(results["extra_gaps"], "chip-extra", "~"), unsafe_allow_html=True)
                else:
                    st.markdown('<div style="color:var(--accent);margin-top:0.8rem;font-size:0.85rem">All top JD terms are present ✓</div>', unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with col_chart:
                st.markdown("""
                <div class="glass-card">
                  <div class="card-label">📊 Top JD Keywords</div>
                  <div class="card-desc">
                    <span style="color:var(--accent)">■</span> In resume &nbsp;
                    <span style="color:#ef5350">■</span> Missing
                  </div>
                """, unsafe_allow_html=True)
                if results["top_jd_terms"]:
                    resume_set = set(results["resume_tokens"])
                    st.plotly_chart(
                        make_keyword_bar(results["top_jd_terms"][:12], resume_set),
                        use_container_width=True,
                        config={"displayModeBar": False},
                    )
                st.markdown("</div>", unsafe_allow_html=True)

        # Row 4: Suggestions
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div class="section-header">
          <div class="section-icon">💡</div>
          <h2>RECOMMENDATIONS</h2>
        </div>
        """, unsafe_allow_html=True)

        col_sug, col_ats = st.columns([1, 1], gap="large")

        with col_sug:
            st.markdown('<div class="glass-card"><div class="card-label">Resume Strategy</div>', unsafe_allow_html=True)
            if results["suggestions"]:
                st.markdown(render_suggestions(results["suggestions"]), unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_ats:
            st.markdown('<div class="glass-card"><div class="card-label">ATS Optimisation</div>', unsafe_allow_html=True)
            if results["ats_tips"]:
                st.markdown(render_suggestions(results["ats_tips"], "ats-item"), unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # Technical details (collapsed)
        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander("🔬 Technical Details"):
            col_r, col_j = st.columns(2)
            with col_r:
                st.markdown("**Resume tokens (first 40)**")
                st.code(" · ".join(results["resume_tokens"][:40]), language=None)
            with col_j:
                st.markdown("**JD tokens (first 40)**")
                st.code(" · ".join(results["jd_tokens"][:40]), language=None)
            st.markdown(f"""
            - Resume tokens: `{len(results['resume_tokens'])}`  
            - JD tokens: `{len(results['jd_tokens'])}`  
            - Vocabulary overlap: `{len(set(results['resume_tokens']) & set(results['jd_tokens']))} terms`  
            - Raw cosine similarity: `{results['score'] / 100:.4f}`
            """)

    # ── FOOTER ────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="footer-wrap">
      <div class="footer-stack">
        <span class="footer-tag">Python</span>
        <span class="footer-tag">Streamlit</span>
        <span class="footer-tag">scikit-learn</span>
        <span class="footer-tag">NLTK</span>
        <span class="footer-tag">pdfplumber</span>
        <span class="footer-tag">Plotly</span>
        <span class="footer-tag">TF-IDF</span>
        <span class="footer-tag">Cosine Similarity</span>
      </div>
      <div class="footer-copy">RESUME–JOB SYNC &nbsp;·&nbsp; AI Recruitment Intelligence</div>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()