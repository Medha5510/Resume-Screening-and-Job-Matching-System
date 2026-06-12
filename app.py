# app.py
import os
import json
import shutil
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from src.parser import parse_resume, parse_job_description
from src.embedder import build_vector_store, search
from src.scorer import score_resume
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse


app = FastAPI(title="Resume Screener API", version="1.0")

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/ui")
def ui():
    return FileResponse("static/index.html")

UPLOAD_DIR = "data/resumes"


os.makedirs(UPLOAD_DIR, exist_ok=True)

# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"message": "Resume Screener API is running!"}

# ── Upload + Score a single resume against a JD ───────────────────────────────
@app.post("/score")
async def score(
    resume: UploadFile = File(...),
    job_description: str = Form(...)
):
    # Save uploaded PDF
    pdf_path = os.path.join(UPLOAD_DIR, resume.filename)
    with open(pdf_path, "wb") as f:
        shutil.copyfileobj(resume.file, f)

    # Parse
    parsed = parse_resume(pdf_path)
    if not parsed["sections"]:
        return JSONResponse(status_code=400, content={"error": "Could not extract text from resume."})

    # Build chunks
    chunks = [
        {"section": section, "content": content, "source": parsed["source"]}
        for section, content in parsed["sections"].items()
    ]

    # Embed + store
    build_vector_store(chunks)

    # Score
    result = score_resume(chunks, job_description)
    result["candidate"] = resume.filename
    result["sections_found"] = list(parsed["sections"].keys())
    result["metadata"] = parsed["metadata"]

    return JSONResponse(content=result)

# ── Score multiple resumes and rank them ──────────────────────────────────────
@app.post("/rank")
async def rank(
    resumes: list[UploadFile] = File(...),
    job_description: str = Form(...)
):
    rankings = []

    for resume in resumes:
        # Save
        pdf_path = os.path.join(UPLOAD_DIR, resume.filename)
        with open(pdf_path, "wb") as f:
            shutil.copyfileobj(resume.file, f)

        # Parse
        parsed = parse_resume(pdf_path)
        if not parsed["sections"]:
            rankings.append({"candidate": resume.filename, "error": "Could not extract text"})
            continue

        # Chunks
        chunks = [
            {"section": section, "content": content, "source": parsed["source"]}
            for section, content in parsed["sections"].items()
        ]

        # Embed
        build_vector_store(chunks)

        # Score
        result = score_resume(chunks, job_description)
        result["candidate"] = resume.filename
        rankings.append(result)

    # Sort by ATS score descending
    rankings.sort(key=lambda x: x.get("ats_score", 0), reverse=True)

    return JSONResponse(content={"rankings": rankings})

# ── Parse only (no scoring) ───────────────────────────────────────────────────
@app.post("/parse")
async def parse_only(resume: UploadFile = File(...)):
    pdf_path = os.path.join(UPLOAD_DIR, resume.filename)
    with open(pdf_path, "wb") as f:
        shutil.copyfileobj(resume.file, f)

    parsed = parse_resume(pdf_path)
    return JSONResponse(content={
        "source": parsed["source"],
        "sections": list(parsed["sections"].keys()),
        "metadata": parsed["metadata"],
        "preview": parsed["clean_text"][:500]
    })