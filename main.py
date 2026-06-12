import json
from src.parser import parse_resume
from src.embedder import build_vector_store, search
from src.scorer import score_resume

# Step 1: Parse resume
result = parse_resume("data/resumes/Medha_CV (1).pdf")
print(f"Sections found: {list(result['sections'].keys())}")

# Step 2: Build chunks
chunks = [
    {"section": section, "content": content, "source": result["source"]}
    for section, content in result["sections"].items()
]

# Step 3: Build vector store
build_vector_store(chunks)

# Step 4: Define a sample JD
job_description = """
We are looking for a Machine Learning Engineer with strong Python skills.
Requirements:
- Proficiency in Python, TensorFlow or PyTorch
- Experience with NLP and LLMs
- Familiarity with LangChain and RAG architectures
- Knowledge of FastAPI for model deployment
- Experience with SQL and data preprocessing
- Good understanding of Deep Learning concepts
"""

# Step 5: Score the resume
print("\nScoring resume against JD...")
score = score_resume(chunks, job_description)

print("\n=== ATS SCORE RESULT ===")
print(json.dumps(score, indent=2))