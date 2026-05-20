# ================================================================
# data/sample_data.py - Sample Resumes, JDs, and Policies
#
# USE THESE FOR:
# - Testing without real PDFs
# - Demonstrating the platform
# - Portfolio showcase
# ================================================================

# ================================================================
# SAMPLE JOB DESCRIPTIONS
# ================================================================

SAMPLE_JD_GENAI_ENGINEER = """
Job Title: Generative AI Engineer
Company: TechCorp AI Labs
Location: Remote / Bangalore

About the Role:
We are looking for a talented Generative AI Engineer to join our team.
You will build intelligent AI systems using modern LLM frameworks.

Required Skills:
- Python (3+ years)
- LangChain or LangGraph
- RAG (Retrieval Augmented Generation)
- Vector databases (ChromaDB, Pinecone, or similar)
- REST APIs / FastAPI
- Prompt engineering
- LLM integration (OpenAI, Groq, or similar)

Preferred Skills:
- Streamlit or Gradio
- Docker
- PostgreSQL
- Pydantic

Responsibilities:
- Design and build multi-agent AI systems
- Implement RAG pipelines for enterprise knowledge bases
- Optimize LLM prompts for production use
- Deploy AI applications using FastAPI and Streamlit
- Collaborate with product team on AI features

Minimum Experience: 2 years
Seniority: Mid-level
"""

SAMPLE_JD_ML_ENGINEER = """
Job Title: Machine Learning Engineer
Company: DataDriven Inc.
Location: Hyderabad / Remote

About the Role:
Seeking an ML Engineer to productionize machine learning models.

Required Skills:
- Python
- PyTorch or TensorFlow
- Scikit-learn
- MLflow or similar MLOps tools
- SQL and data pipelines
- Model deployment (FastAPI, Flask)
- Docker and Kubernetes basics

Preferred Skills:
- Spark or Dask
- AWS SageMaker
- Feature engineering
- A/B testing

Responsibilities:
- Train and evaluate ML models
- Build data pipelines
- Deploy models to production
- Monitor model performance

Minimum Experience: 3 years
Seniority: Mid-level to Senior
"""


# ================================================================
# SAMPLE CANDIDATE RESUMES (as text)
# ================================================================

SAMPLE_RESUME_ALICE = """
Alice Johnson
Email: alice.johnson@email.com | Phone: +91-9876543210 | Location: Bangalore

SUMMARY
Python developer with 3 years of experience building AI-powered applications.
Passionate about LLMs, RAG systems, and modern GenAI engineering.

SKILLS
Python, LangChain, ChromaDB, FastAPI, Streamlit, Pydantic, REST APIs,
Sentence Transformers, Docker, PostgreSQL, Git, Prompt Engineering,
Vector Databases, Groq API, OpenAI API

WORK EXPERIENCE

Senior AI Developer | InnovateTech | Jan 2023 - Present (18 months)
- Built RAG chatbot using LangChain + ChromaDB serving 5000+ users daily
- Designed REST APIs with FastAPI for LLM integrations
- Reduced LLM response latency by 40% through prompt optimization
Technologies: Python, LangChain, ChromaDB, FastAPI, Groq

Junior Developer | StartupXYZ | Jun 2021 - Dec 2022 (18 months)
- Developed Python scripts for data pipeline automation
- Built Streamlit dashboards for business analytics
Technologies: Python, Streamlit, PostgreSQL, pandas

PROJECTS

AI Document Assistant
- Built multi-document QA system using RAG + LangChain
- Achieved 89% answer accuracy on enterprise documents
Technologies: Python, LangChain, ChromaDB, OpenAI, FastAPI

Interview Prep Bot
- Created AI interview coach using Groq API + Streamlit
- 200+ active users
Technologies: Python, Groq, Streamlit, Pydantic

EDUCATION
B.Tech Computer Science | VTU | 2021
"""

SAMPLE_RESUME_BOB = """
Bob Smith
Email: bob.smith@email.com | Phone: +91-9988776655 | Location: Pune

SUMMARY
Backend developer with 4 years experience. Recently transitioning to AI/ML.
Strong Python and API development background.

SKILLS
Python, Django, Flask, REST APIs, PostgreSQL, MySQL, Redis,
Docker, Git, NumPy, Pandas, Scikit-learn, Basic ML

WORK EXPERIENCE

Backend Developer | WebCorp | Mar 2021 - Present (3 years)
- Built scalable REST APIs serving 1M+ requests/day
- Implemented Redis caching reducing DB load by 60%
- Led team of 3 backend developers
Technologies: Python, Django, PostgreSQL, Redis, Docker

Junior Developer | LocalTech | Jul 2020 - Feb 2021 (8 months)
- Developed internal tools using Flask
Technologies: Python, Flask, MySQL

PROJECTS

ML Price Predictor
- Built house price prediction model using Scikit-learn
- Deployed as Flask API
Technologies: Python, Scikit-learn, Flask, pandas

EDUCATION
B.E. Information Technology | Pune University | 2020
"""

SAMPLE_RESUME_CAROL = """
Carol Martinez
Email: carol.m@email.com | Phone: +91-9123456789 | Location: Chennai

SUMMARY
Fresh graduate with strong ML fundamentals and project experience.
Completed multiple GenAI projects during final year.

SKILLS
Python, PyTorch, TensorFlow, Scikit-learn, Hugging Face Transformers,
LangChain (basics), ChromaDB (basics), Streamlit, NumPy, Pandas, Git

WORK EXPERIENCE

AI Intern | AIStartup | May 2024 - Aug 2024 (4 months)
- Implemented text classification models using Hugging Face
- Built basic chatbot using LangChain and OpenAI API
Technologies: Python, Hugging Face, LangChain, Streamlit

PROJECTS

Sentiment Analysis System
- Built sentiment classifier with 92% accuracy
Technologies: Python, PyTorch, Hugging Face Transformers

RAG Study Assistant (Final Year Project)
- Created study assistant using RAG + LangChain + ChromaDB
- Indexed 500+ textbooks and research papers
Technologies: Python, LangChain, ChromaDB, Streamlit, Sentence Transformers

EDUCATION
B.Tech AI & ML | Anna University | 2024 | CGPA: 8.9/10
"""


# ================================================================
# HIRING POLICIES FOR RAG
# ================================================================

HIRING_POLICIES = [
    {
        "text": """Interview Policy - Technical Assessment
All technical candidates must be assessed on core programming skills first.
Interviewers should start with fundamentals before advanced topics.
Difficulty should increase gradually across the interview.
Maximum interview duration: 45 minutes. Maximum questions: 10.
Never ask more than 2 follow-up questions on the same topic.""",
        "source": "interview_policy.pdf"
    },
    {
        "text": """Shortlisting Guidelines
Candidates scoring above 0.70 semantic match = Strong Match (auto-shortlist).
Candidates scoring 0.50-0.70 = Moderate Match (review manually).
Candidates below 0.50 = Weak Match (typically rejected).
Transferable skills should be considered. Do not reject based on exact keyword mismatch.
University or company brand should have NO impact on shortlisting decision.""",
        "source": "shortlisting_guidelines.pdf"
    },
    {
        "text": """Final Hiring Decision Framework
Strong Hire: Overall score >= 0.80. Offer within 2 business days.
Hire: Overall score 0.65-0.79. Standard offer process.
Maybe: Overall score 0.50-0.64. Requires additional review.
No Hire: Score below 0.50. Send rejection within 5 business days.
All rejection reasons must be documented and be skill-based only.""",
        "source": "hiring_framework.pdf"
    },
    {
        "text": """Fair Hiring Policy
The platform must not discriminate based on gender, age, ethnicity, or religion.
All evaluation criteria must be job-relevant and skill-based.
Interview questions must be professional and role-appropriate.
Candidates must be evaluated solely on technical competence and communication.""",
        "source": "fair_hiring_policy.pdf"
    },
    {
        "text": """Role-Specific Expectations - AI/ML Engineer
Required: Python proficiency, understanding of LLMs, API development experience.
Preferred: LangChain/LangGraph, RAG experience, vector database knowledge.
Senior level: Should demonstrate system design thinking and architecture reasoning.
Mid level: Should show practical implementation ability and debugging skills.
Junior level: Strong fundamentals and learning potential is acceptable.""",
        "source": "role_expectations.pdf"
    },
]


def get_all_policy_texts() -> list:
    """Return all policy texts for RAG indexing"""
    return [p["text"] for p in HIRING_POLICIES]

def get_all_policy_sources() -> list:
    """Return all policy source names for RAG indexing"""
    return [p["source"] for p in HIRING_POLICIES]