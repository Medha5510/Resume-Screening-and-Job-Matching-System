# src/scorer.py
import os
import json
from groq import Groq
from dotenv import load_dotenv
from src.embedder import search

load_dotenv()

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def score_resume(resume_chunks: list, job_description: str) -> dict:
    """
    Takes resume chunks and a JD, returns ATS score + feedback from Groq LLM.
    """
    # Step 1: Retrieve most relevant chunks for this JD
    top_chunks = search(job_description, top_k=4)
    
    # Step 2: Build context from retrieved chunks
    resume_context = ""
    for chunk in top_chunks:
        resume_context += f"\n[{chunk['section']}]\n{chunk['content']}\n"

    # Step 3: Prompt the LLM
    prompt = f"""
You are an expert ATS (Applicant Tracking System) and resume reviewer.

Below is a candidate's resume content:
{resume_context}

Below is the Job Description:
{job_description}

Analyze the resume against the job description and respond ONLY with a JSON object in this exact format:
{{
  "ats_score": <number 0-100>,
  "matched_skills": [<list of matching skills/keywords>],
  "missing_skills": [<list of important skills from JD not found in resume>],
  "section_scores": {{
    "Skills": <0-100>,
    "Experience": <0-100>,
    "Education": <0-100>
  }},
  "feedback": "<2-3 sentences of personalized improvement advice>",
  "verdict": "<one of: Strong Match, Good Match, Partial Match, Weak Match>"
}}

Return only the JSON. No explanation, no markdown, no extra text.
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )

    raw = response.choices[0].message.content.strip()

    # Step 4: Parse and return
    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        # If LLM adds extra text, extract JSON from it
        import re
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        result = json.loads(match.group()) if match else {"error": "Failed to parse", "raw": raw}

    return result