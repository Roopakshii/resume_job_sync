#!/usr/bin/env bash
# setup.sh — One-shot setup script for Resume–Job Sync
# Run:  bash setup.sh

set -e

echo ""
echo "══════════════════════════════════════════"
echo "   RESUME–JOB SYNC  ·  Environment Setup"
echo "══════════════════════════════════════════"
echo ""

# 1. Create virtual environment
echo "▸ Creating virtual environment..."
python3 -m venv .venv

# 2. Activate
source .venv/bin/activate

# 3. Upgrade pip silently
pip install --upgrade pip -q

# 4. Install dependencies
echo "▸ Installing dependencies from requirements.txt..."
pip install -r requirements.txt -q

# 5. Download NLTK data
echo "▸ Downloading NLTK corpora (punkt, stopwords, wordnet)..."
python3 -c "
import nltk
for pkg in ['punkt','punkt_tab','stopwords','wordnet','omw-1.4']:
    nltk.download(pkg, quiet=True)
print('  NLTK data ready.')
"

echo ""
echo "✅  Setup complete!"
echo ""
echo "▸ To run the app:"
echo "     source .venv/bin/activate"
echo "     streamlit run app.py"
echo ""
