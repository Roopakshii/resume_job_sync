# ⚡ Resume–Job Sync
### AI-Powered Resume Matching & Skill Gap Analysis System

> Built with Python · Streamlit · scikit-learn · NLTK · pdfplumber · Plotly

---

## 📸 What It Does

Resume–Job Sync is a **production-grade AI recruitment platform** that:

1. Extracts text from an uploaded resume PDF
2. Accepts a pasted job description
3. Runs a full NLP preprocessing pipeline
4. Converts both texts into TF-IDF vectors
5. Computes cosine similarity for a **match percentage**
6. Detects **skill gaps** (what the JD requires that your resume lacks)
7. Provides **ATS optimisation** and **improvement suggestions**
8. Displays everything on a **premium dark-theme dashboard**

---

## 🗂️ Project Structure

```
resume_job_sync/
│
├── app.py                          ← Main Streamlit application (UI + logic)
├── requirements.txt                ← Python dependencies
├── setup.sh                        ← One-shot setup script (macOS / Linux)
├── README.md                       ← This file
│
├── utils/
│   ├── __init__.py                 ← Package init (imports all modules)
│   ├── nlp_processor.py            ← NLP pipeline (tokenize, lemmatize, etc.)
│   ├── pdf_extractor.py            ← PDF text extraction (pdfplumber)
│   └── matcher.py                  ← TF-IDF + cosine similarity + gap analysis
│
└── data/
    ├── sample_resumes/
    │   └── sample_resume_1.txt     ← Sample resume (for reference / testing)
    └── sample_jobs/
        └── sample_jd_1.txt         ← Sample job description (for reference)
```

---

## 🚀 Quick Start (VS Code / Terminal)

### Prerequisites
- Python 3.9 or higher
- pip

### Step 1 — Clone / download the project
```bash
cd your_projects_folder
# (place the resume_job_sync folder here)
cd resume_job_sync
```

### Step 2 — Create virtual environment
```bash
python -m venv .venv

# Activate:
# macOS / Linux:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Download NLTK data (one-time)
```bash
python -c "
import nltk
for pkg in ['punkt','punkt_tab','stopwords','wordnet','omw-1.4']:
    nltk.download(pkg, quiet=True)
print('NLTK data ready.')
"
```

### Step 5 — Run the app
```bash
streamlit run app.py
```

The browser opens automatically at `http://localhost:8501`

---

## 🧠 Architecture & ML/NLP Logic

### 1. PDF Text Extraction (`utils/pdf_extractor.py`)
- Uses **pdfplumber** (built on pdfminer) to parse PDF content streams
- Opens PDF from `BytesIO` — no temp file written to disk
- Extracts per-page text and joins with newlines
- Handles multi-column, tables, and varied encodings gracefully

### 2. NLP Preprocessing Pipeline (`utils/nlp_processor.py`)

```
Raw Text
  │
  ▼
Step 1 — Lowercase
  │  "Python Developer" → "python developer"
  ▼
Step 2 — Strip URLs, emails, phone numbers
  │  Noise removal
  ▼
Step 3 — Remove punctuation & digits
  │  Keep only a-z and spaces
  ▼
Step 4 — Tokenize
  │  NLTK word_tokenize → list of words
  ▼
Step 5 — Remove stopwords
  │  NLTK English corpus + custom domain stops
  ▼
Step 6 — Lemmatize
  │  WordNetLemmatizer: "designing" → "design"
  ▼
Clean token list + joined string
```

### 3. TF-IDF Vectorization (`utils/matcher.py`)
- `TfidfVectorizer(ngram_range=(1,2), max_features=5000, sublinear_tf=True)`
- Fits on **both** the resume and JD together
- Each document becomes a sparse vector of TF-IDF weights
- **TF** = how often a term appears in the doc
- **IDF** = log(N / df) — rare terms get higher weight
- `sublinear_tf=True` replaces raw TF with `1 + log(TF)` to dampen frequency bias
- `ngram_range=(1,2)` captures "machine learning", "data analysis" as single features

### 4. Cosine Similarity
```
similarity = (resume_vec · jd_vec) / (||resume_vec|| × ||jd_vec||)

Range: 0.0 (no overlap) → 1.0 (identical)
Multiplied by 100 for percentage display.
```

Cosine similarity is ideal here because:
- It's **length-independent** (a short resume vs long JD is fair)
- It measures **direction** of the vector, not magnitude
- It's the industry standard for document matching

### 5. Skill Gap Analysis
- A curated taxonomy of **100+ technical and soft skills** is maintained
- The matcher checks which skills appear in the JD text (raw, lowercased)
- Cross-references against the resume text
- `missing = jd_skills - resume_skills`
- Additionally extracts **top TF-IDF weighted JD terms** not in the resume

### 6. Suggestions Engine
- Rule-based engine generating context-aware tips based on:
  - Match score bracket
  - Specific missing skills
  - Resume word count
  - Presence of GitHub/portfolio links
  - Quantified achievements detection

---

## 🎨 UI Architecture

| Component | Technology |
|-----------|-----------|
| App framework | Streamlit |
| Styling | Custom CSS (glassmorphism, dark theme, animations) |
| Score gauge | Plotly Indicator / Gauge |
| Keyword chart | Plotly horizontal bar |
| Fonts | Orbitron (brand), Space Grotesk (body), JetBrains Mono (code) |
| Animations | CSS keyframes (fadeSlideDown, pulse, slideInLeft) |
| Color scheme | #050a12 base · #00d4aa accent · #4fc3f7 secondary |

---

## 🔮 Future Scope Ideas

1. **Semantic matching with BERT** — Replace TF-IDF with sentence-transformer embeddings for context-aware similarity (e.g. "software engineer" ≈ "developer")
2. **Multi-resume comparison** — Upload 5 resumes, rank them against one JD
3. **AI resume rewriter** — Use an LLM to auto-rewrite weak bullets with JD keywords inserted
4. **Salary predictor** — Predict salary band from skills and experience using regression
5. **Cover letter generator** — Auto-generate tailored cover letters from resume + JD
6. **Job board scraper** — Scrape LinkedIn / Naukri and auto-match resume to live listings
7. **Interview question generator** — Generate likely interview questions based on skill gaps
8. **Multi-language support** — Extend NLP pipeline to Hindi, German, French JDs
9. **Resume score history** — Track improvement across iterations with a database backend
10. **API endpoint** — Wrap the matcher as a FastAPI microservice for integration

---

## 📦 Dependencies Explained

| Package | Purpose |
|---------|---------|
| `streamlit` | Web app framework — turns Python into a browser UI |
| `nltk` | NLP toolkit — tokenization, stopwords, lemmatization |
| `scikit-learn` | TF-IDF vectorizer + cosine similarity |
| `pdfplumber` | PDF text extraction (character-position based) |
| `plotly` | Interactive gauge and bar charts |
| `pandas` | DataFrame operations for structured data |
| `numpy` | Array operations for TF-IDF matrix manipulation |
| `Pillow` | Image processing (future: resume thumbnail preview) |

---

## ⚡ Tips for Best Results

- Use a **text-based PDF** (not a scanned image). If your PDF is scanned, convert it first with OCR software.
- **Longer JDs** produce better gap analysis — include requirements, nice-to-haves, and responsibilities.
- Paste the **complete JD**, not just bullet points.
- After seeing the missing skills, **re-upload a revised resume** to watch the score improve.

---

*Resume–Job Sync · AI Recruitment Intelligence · Built with NLP + Machine Learning*
