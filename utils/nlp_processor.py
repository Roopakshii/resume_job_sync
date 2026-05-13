"""
utils/nlp_processor.py
======================
Core NLP preprocessing pipeline for Resume-Job Sync.

Pipeline:
  1. Lowercase normalization
  2. Tokenization (word-level)
  3. Punctuation / special-character removal
  4. Stopword removal (NLTK English corpus)
  5. Lemmatization (WordNetLemmatizer)

Returns cleaned tokens and a joined string ready for TF-IDF.
"""

import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ── Download required NLTK assets once ───────────────────────────────────────
_NLTK_PACKAGES = ["punkt", "stopwords", "wordnet", "omw-1.4", "punkt_tab"]
for _pkg in _NLTK_PACKAGES:
    try:
        nltk.data.find(f"tokenizers/{_pkg}" if "punkt" in _pkg else f"corpora/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)

# ── Module-level singletons (created once, reused) ───────────────────────────
try:
    _LEMMATIZER = WordNetLemmatizer()
    _STOP_WORDS  = set(stopwords.words("english"))
    _NLTK_READY  = True
except LookupError:
    # NLTK corpora not yet downloaded — fallback to simple mode
    _LEMMATIZER  = None
    _STOP_WORDS  = {
        "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
        "he","him","his","she","her","hers","it","its","they","them","their",
        "what","which","who","this","that","these","those","am","is","are","was",
        "were","be","been","being","have","has","had","do","does","did","will",
        "would","could","should","may","might","shall","can","need","dare","used",
        "a","an","the","and","but","if","or","because","as","at","by","for",
        "with","about","against","between","of","during","before","after","above",
        "below","to","from","in","out","on","off","over","under","then","than",
        "so","no","not","only","same","too","very","just","both","each","few",
        "more","most","other","some","such","own","s","t","don","ll","ve","re",
    }
    _NLTK_READY  = False

# Extra domain-neutral fillers we strip from both resume and JD text
_EXTRA_STOPS = {
    "experience", "work", "working", "years", "year", "month", "months",
    "ability", "strong", "knowledge", "good", "excellent", "required",
    "preferred", "must", "will", "also", "etc", "role", "position",
    "candidate", "responsibilities", "company", "team", "including",
    "using", "use", "used", "make", "ensure", "help", "provide",
}
_STOP_WORDS.update(_EXTRA_STOPS)


# ─────────────────────────────────────────────────────────────────────────────
def clean_text(raw_text: str) -> str:
    """
    Return the raw text with minimal sanitisation:
      - collapse whitespace / newlines
      - strip non-ASCII junk
    Does NOT lemmatize or remove stopwords — used for display purposes.
    """
    if not raw_text:
        return ""
    text = raw_text.encode("ascii", errors="ignore").decode()   # drop non-ASCII
    text = re.sub(r"\s+", " ", text).strip()                    # collapse whitespace
    return text


def preprocess(text: str) -> tuple[list[str], str]:
    """
    Full NLP preprocessing pipeline.

    Parameters
    ----------
    text : str
        Raw text (resume body or job description).

    Returns
    -------
    tokens : list[str]
        Individual processed tokens (useful for skill-gap analysis).
    joined : str
        Space-joined token string (fed into TF-IDF vectorizer).

    Pipeline steps
    ──────────────
    Step 1 – Lowercase
        'Python Developer' → 'python developer'

    Step 2 – Remove URLs, emails, phone numbers
        Noise that doesn't add semantic value.

    Step 3 – Remove punctuation & digits
        Keeps only alphabetic characters.

    Step 4 – Tokenize
        Split on whitespace into individual words.

    Step 5 – Remove stopwords
        'and', 'the', 'is', … add no discriminatory signal.

    Step 6 – Lemmatize
        'designing' → 'design', 'databases' → 'database'
        Reduces vocabulary; improves cosine similarity recall.
    """
    if not text:
        return [], ""

    # Step 1: lowercase
    text = text.lower()

    # Step 2: strip URLs, emails, phone patterns
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\+?\d[\d\s\-().]{7,}\d", " ", text)

    # Step 3: remove punctuation & digits, keep letters and spaces
    text = re.sub(r"[^a-z\s]", " ", text)

    # Step 4: tokenize (NLTK word_tokenize if available, else simple split)
    if _NLTK_READY:
        tokens = word_tokenize(text)
    else:
        tokens = text.split()

    # Step 5: stopword removal + length filter (drop single chars)
    tokens = [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]

    # Step 6: lemmatize (skip if NLTK unavailable — basic stemming via rstrip)
    if _NLTK_READY and _LEMMATIZER:
        tokens = [_LEMMATIZER.lemmatize(t) for t in tokens]
    else:
        # No lemmatization in fallback — keep tokens as-is
        # (NLTK download will fix this in the user's real environment)
        pass

    return tokens, " ".join(tokens)


def extract_keyword_set(text: str) -> set[str]:
    """
    Return the set of meaningful keywords from a text.
    Used to compute the skill-gap (JD keywords not in resume).
    """
    tokens, _ = preprocess(text)
    return set(tokens)
