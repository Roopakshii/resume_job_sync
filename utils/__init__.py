# utils/__init__.py
# Makes utils a proper Python package
from utils.nlp_processor import preprocess, extract_keyword_set, clean_text
from utils.pdf_extractor import extract_text_from_pdf
from utils.matcher import compute_match
