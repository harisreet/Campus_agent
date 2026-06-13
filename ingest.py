"""
ingest.py
---------
Loads PDF documents from data/university_docs, extracts text (using
pdfplumber for native text, falls back to pytesseract OCR for scanned pages),
splits into chunks, embeds with HuggingFace, and persists into ChromaDB.

Run once (or whenever documents change):
    python ingest.py
"""

import os
import sys
from pathlib import Path

import pdfplumber
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ── Config ────────────────────────────────────────────────────────────────────
DOCS_FOLDER   = Path("data/university_docs")
CHROMA_DIR    = "chroma_db"
EMBED_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE    = 600
CHUNK_OVERLAP = 80

# Tesseract / Poppler paths (only needed for OCR fallback)
TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
POPPLER_PATH  = r"C:\poppler\Library\bin"

# ── Helper: extract text from one PDF ────────────────────────────────────────
def extract_text_pdfplumber(pdf_path: Path) -> str:
    """Extract text using pdfplumber (works on text-based PDFs)."""
    text = ""
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text.strip()


def extract_text_ocr(pdf_path: Path) -> str:
    """OCR fallback using pdf2image + pytesseract for scanned PDFs."""
    try:
        import pytesseract
        from pdf2image import convert_from_path

        pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
        images = convert_from_path(str(pdf_path), poppler_path=POPPLER_PATH)
        text = ""
        for img in images:
            text += pytesseract.image_to_string(img) + "\n"
        return text.strip()
    except Exception as e:
        print(f"   [OCR ERROR] {e}")
        return ""


def extract_text(pdf_path: Path) -> str:
    """Try native extraction first; fall back to OCR if needed."""
    text = extract_text_pdfplumber(pdf_path)
    if len(text) > 50:                       # got usable text
        print(f"   -> Extracted {len(text)} chars via pdfplumber")
        return text

    print(f"   -> pdfplumber got little text ({len(text)} chars), trying OCR...")
    text = extract_text_ocr(pdf_path)
    if text:
        print(f"   -> OCR extracted {len(text)} chars")
    else:
        print("   -> WARNING: no text extracted from this file!")
    return text


# ── Load PDFs ─────────────────────────────────────────────────────────────────
pdf_files = list(DOCS_FOLDER.glob("*.pdf"))
if not pdf_files:
    raise FileNotFoundError(f"No PDFs found in {DOCS_FOLDER}")

documents = []
for pdf_path in pdf_files:
    print(f"[PDF] Loading: {pdf_path.name}")
    text = extract_text(pdf_path)
    if text:
        documents.append(
            Document(
                page_content=text,
                metadata={"source": pdf_path.name},
            )
        )

print(f"\nTotal documents loaded: {len(documents)}")

if not documents:
    print("ERROR: No text could be extracted. Ensure Tesseract and Poppler are installed.")
    sys.exit(1)

# ── Split ─────────────────────────────────────────────────────────────────────
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)
chunks = splitter.split_documents(documents)
print(f"Total chunks created: {len(chunks)}")

if not chunks:
    print("ERROR: Splitting produced zero chunks.")
    sys.exit(1)

# ── Embed & Store ─────────────────────────────────────────────────────────────
print("\nCreating embeddings (this may take a moment)...")
embedding = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

# Remove existing DB to avoid stale data
import shutil
if Path(CHROMA_DIR).exists():
    shutil.rmtree(CHROMA_DIR)
    print(f"Removed old ChromaDB at '{CHROMA_DIR}'")

db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding,
    persist_directory=CHROMA_DIR,
)

print(f"ChromaDB persisted at '{CHROMA_DIR}' with {len(chunks)} chunks.")
print("Ready to run the Campus Help Agent!")