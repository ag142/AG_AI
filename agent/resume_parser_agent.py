# ============================================================
# agents/resume_parser_agent.py — Resume Parser Agent
#
# Responsibilities:
#  1. Accept PDF bytes or a file path
#  2. Extract raw text (with OCR fallback)
#  3. Call LLM to parse structured fields
#  4. Validate and return ParsedResume schema
# ============================================================

import logging
from pathlib import Path
from typing import Union

from schemas import ParsedResume, Education, WorkExperience, Project
from tools.pdf_parser import extract_text_from_pdf
from tools.llm_client import call_llm_json
from prompt.templates import RESUME_PARSER_SYSTEM, RESUME_PARSER_USER

logger = logging.getLogger(__name__)


class ResumeParserAgent:
    """
    Parses a PDF resume into a structured ParsedResume object.

    Token optimisation:
    - We truncate resume text to 3000 chars before sending to LLM.
      Most relevant information is captured; full text kept in `raw_text`
      for potential RAG indexing but NOT resent to the LLM on every call.
    """

    MAX_TEXT_TOKENS = 3000   # rough character limit sent to LLM

    def parse(self, source: Union[str, bytes, Path]) -> ParsedResume:
        """
        Parse a resume from a PDF source.

        Args:
            source: File path, Path object, or raw PDF bytes.

        Returns:
            ParsedResume — validated Pydantic model.
        """
        # Step 1: Extract text from PDF
        logger.info("Extracting text from PDF...")
        full_text = extract_text_from_pdf(source)

        if not full_text.strip():
            logger.error("Could not extract any text from PDF.")
            return ParsedResume(candidate_name="Extraction Failed", raw_text="")

        # Step 2: Truncate for LLM (saves tokens; full text stays in raw_text)
        truncated = full_text[: self.MAX_TEXT_TOKENS]
        if len(full_text) > self.MAX_TEXT_TOKENS:
            logger.debug(f"Resume text truncated from {len(full_text)} to {self.MAX_TEXT_TOKENS} chars.")

        # Step 3: Call LLM to extract structured fields
        logger.info("Calling LLM for resume structure extraction...")
        user_prompt = RESUME_PARSER_USER.format(resume_text=truncated)
        parsed_dict = call_llm_json(RESUME_PARSER_SYSTEM, user_prompt)

        if "error" in parsed_dict:
            logger.error(f"LLM parse error: {parsed_dict}")
            return ParsedResume(
                candidate_name="Parse Error",
                raw_text=full_text,
            )

        # Step 4: Build validated Pydantic model
        try:
            # Map nested dicts to Pydantic sub-models
            education = [Education(**e) for e in parsed_dict.get("education", [])]
            experience = [WorkExperience(**x) for x in parsed_dict.get("experience", [])]
            projects = [Project(**p) for p in parsed_dict.get("projects", [])]

            resume = ParsedResume(
                candidate_name=parsed_dict.get("candidate_name", "Unknown"),
                email=parsed_dict.get("email", ""),
                phone=parsed_dict.get("phone", ""),
                location=parsed_dict.get("location", ""),
                summary=parsed_dict.get("summary", ""),
                skills=parsed_dict.get("skills", []),
                total_experience_years=float(parsed_dict.get("total_experience_years", 0)),
                education=education,
                experience=experience,
                projects=projects,
                raw_text=full_text,   # full text stored but not resent to LLM
            )
            logger.info(f"Resume parsed: {resume.candidate_name} | Skills: {len(resume.skills)}")
            return resume

        except Exception as e:
            logger.error(f"Pydantic validation failed: {e}. Raw dict: {parsed_dict}")
            # Graceful fallback with minimal data
            return ParsedResume(
                candidate_name=parsed_dict.get("candidate_name", "Unknown"),
                skills=parsed_dict.get("skills", []),
                raw_text=full_text,
            )

    def parse_from_text(self, text: str, candidate_name: str = "Unknown") -> ParsedResume:
        """
        Parse resume from plain text (useful for testing without PDFs).
        """
        truncated = text[: self.MAX_TEXT_TOKENS]
        parsed_dict = call_llm_json(
            RESUME_PARSER_SYSTEM,
            RESUME_PARSER_USER.format(resume_text=truncated),
        )
        if "error" in parsed_dict:
            return ParsedResume(candidate_name=candidate_name, raw_text=text)

        education = [Education(**e) for e in parsed_dict.get("education", [])]
        experience = [WorkExperience(**x) for x in parsed_dict.get("experience", [])]
        projects = [Project(**p) for p in parsed_dict.get("projects", [])]

        return ParsedResume(
            candidate_name=parsed_dict.get("candidate_name", candidate_name),
            email=parsed_dict.get("email", ""),
            skills=parsed_dict.get("skills", []),
            total_experience_years=float(parsed_dict.get("total_experience_years", 0)),
            education=education,
            experience=experience,
            projects=projects,
            raw_text=text,
        )
