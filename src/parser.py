# parser.py
import fitz  # PyMuPDF
import re
import json
from pathlib import Path
from typing import Optional

# ── PII masking patterns ──────────────────────────────────────────────────────
PII_PATTERNS = [
    (r'\b[\w.-]+@[\w.-]+\.\w+\b',          '[EMAIL]'),
    (r'\+?\d[\d\s\-().]{7,}\d',             '[PHONE]'),
    (r'linkedin\.com/in/[\w-]+',             '[LINKEDIN]'),
    (r'github\.com/[\w-]+',                  '[GITHUB]'),
]

# ── Resume section headers ────────────────────────────────────────────────────
SECTION_HEADERS = [
    "summary", "objective", "profile",
    "education", "academic background",
    "experience", "work experience", "employment", "internship",
    "projects", "personal projects", "academic projects",
    "skills", "technical skills", "core competencies",
    "certifications", "courses", "training",
    "publications", "research", "papers",
    "achievements", "awards", "honors",
    "languages", "interests", "hobbies",
]

# ── Text extraction ───────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract raw text from a PDF using pdfplumber."""
    import pdfplumber
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
    return "\n".join(pages)

def extract_text_from_string(raw_text: str) -> str:
    """Pass-through for plain text JDs (no PDF needed)."""
    return raw_text

# ── Cleaning ──────────────────────────────────────────────────────────────────

def clean_text(text: str, mask_pii: bool = True) -> str:
    """
    Normalize whitespace, remove non-ASCII noise, optionally mask PII.
    Preserves paragraph breaks (double newlines) for section splitting.
    """
    # Normalize unicode dashes, bullets, quotes to ASCII equivalents
    text = text.replace('\u2013', '-').replace('\u2014', '-')
    text = text.replace('\u2022', '-').replace('\u2019', "'")

    # Remove non-printable characters except newlines
    text = re.sub(r'[^\x20-\x7E\n]', ' ', text)

    # Collapse 3+ newlines to 2 (preserve paragraph breaks)
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Collapse multiple spaces on a single line
    text = re.sub(r'[ \t]{2,}', ' ', text)

    if mask_pii:
        for pattern, replacement in PII_PATTERNS:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    return text.strip()

# ── Section detection ─────────────────────────────────────────────────────────

def detect_sections(text: str) -> dict[str, str]:
    """
    Split resume text into named sections.
    Returns: {"Skills": "Python, ML...", "Experience": "...", ...}
    Falls back to {"full_text": text} if no headers detected.
    """
    pattern = r'(?im)^[ \t]*(' + '|'.join(re.escape(h) for h in SECTION_HEADERS) + r')[ \t]*[:\-]?\s*$'
    matches = list(re.finditer(pattern, text))

    if len(matches) < 2:
        return {"full_text": text}

    sections = {}
    for i, match in enumerate(matches):
        header = match.group(1).strip().title()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        if len(content) > 20:  # skip near-empty sections
            sections[header] = content

    return sections

# ── Structured metadata extraction ───────────────────────────────────────────

def extract_metadata(text: str) -> dict:
    """
    Pull lightweight structured fields from raw resume text.
    These attach to chunks as metadata in the vector store.
    """
    metadata = {}

    # Rough experience year count from patterns like "3 years", "2+ years"
    year_matches = re.findall(r'(\d+)\+?\s*years?\s+(?:of\s+)?experience', text, re.IGNORECASE)
    if year_matches:
        metadata["experience_years"] = max(int(y) for y in year_matches)

    # Detect degree level
    for degree in ["Ph.D", "PhD", "M.Tech", "M.S.", "MBA", "B.Tech", "B.E.", "Bachelor", "Master"]:
        if degree.lower() in text.lower():
            metadata["degree"] = degree
            break

    # Tech keyword presence (used for fast pre-filter before embedding search)
    tech_keywords = [
        "python", "java", "javascript", "sql", "machine learning", "deep learning",
        "nlp", "computer vision", "aws", "docker", "kubernetes", "react", "fastapi",
        "tensorflow", "pytorch", "langchain", "llm"
    ]
    found = [kw for kw in tech_keywords if kw in text.lower()]
    if found:
        metadata["detected_skills"] = found

    return metadata

# ── Main public API ───────────────────────────────────────────────────────────

def parse_resume(pdf_path: str, mask_pii: bool = True) -> dict:
    """
    Full resume parse pipeline.
    Returns a structured dict ready to hand to the chunker.

    Output shape:
    {
        "source": "alice_resume.pdf",
        "raw_text": "...",
        "clean_text": "...",
        "sections": {"Skills": "...", "Experience": "..."},
        "metadata": {"degree": "B.Tech", "detected_skills": [...]}
    }
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"Resume not found: {pdf_path}")

    raw_text = extract_text_from_pdf(str(path))
    clean = clean_text(raw_text, mask_pii=mask_pii)
    sections = detect_sections(clean)
    metadata = extract_metadata(clean)

    return {
        "source": path.name,
        "raw_text": raw_text,
        "clean_text": clean,
        "sections": sections,
        "metadata": metadata,
    }

def parse_job_description(jd_text: str) -> dict:
    """
    Parse a plain-text job description.
    JDs typically don't have section headers worth splitting,
    so we return the cleaned full text for recursive chunking downstream.
    """
    clean = clean_text(jd_text, mask_pii=False)  # JDs have no PII to mask

    # Extract required skills/qualifications as lightweight metadata
    metadata = {}
    req_match = re.search(
        r'(requirements?|qualifications?|must.have|you.will.need)[:\s]+(.*?)(?=\n\n|\Z)',
        clean, re.IGNORECASE | re.DOTALL
    )
    if req_match:
        metadata["requirements_block"] = req_match.group(2).strip()[:500]

    return {
        "source": "job_description",
        "clean_text": clean,
        "metadata": metadata,
    }

# ── CLI test ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python parser.py <resume.pdf>")
        sys.exit(1)

    result = parse_resume(sys.argv[1])
    print(f"\n=== Parsed: {result['source']} ===")
    print(f"Sections found: {list(result['sections'].keys())}")
    print(f"Metadata: {json.dumps(result['metadata'], indent=2)}")
    print(f"\nClean text preview:\n{result['clean_text'][:400]}...")