# ============================================================
# agents/skill_matching_agent.py — Skill Matching Agent
#
# Implements Stage 1 candidate ranking:
#  1. Compute semantic similarity (embeddings)
#  2. Pass similarity + profiles to LLM for nuanced reasoning
#  3. Return ResumeMatchResult with score + recommendation
#
# Token optimisation:
#  - Only summaries (not full resumes) are sent to LLM.
#  - Semantic score is pre-computed locally (no API cost).
# ============================================================

import logging
from typing import List

from schemas import ParsedResume, JobDescription, ResumeMatchResult, RecommendationTier
from tools.embeddings import embed_text, cosine_similarity
from tools.llm_client import call_llm_json
from prompt.templates import SKILL_MATCHING_SYSTEM, SKILL_MATCHING_USER

logger = logging.getLogger(__name__)

# Thresholds for tier classification
STRONG_MATCH_THRESHOLD = 0.72
MODERATE_MATCH_THRESHOLD = 0.50


class SkillMatchingAgent:
    """
    Compares candidate resumes against a job description.

    Two-phase approach:
    Phase 1 — Embedding similarity (local, free, fast):
      Embed the combined skill/experience text of candidate and JD,
      compute cosine similarity as a signal.

    Phase 2 — LLM semantic reasoning (API call):
      Pass the pre-computed score plus concise summaries to the LLM
      for nuanced matching (transferable skills, experience alignment).
    """

    def match(self, resume: ParsedResume, jd: JobDescription) -> ResumeMatchResult:
        """
        Match a single candidate against a job description.

        Returns:
            ResumeMatchResult with scores and recommendation tier.
        """
        # ── Phase 1: Semantic similarity (local) ────────────
        semantic_score = self._compute_semantic_similarity(resume, jd)
        logger.debug(f"Semantic score for {resume.candidate_name}: {semantic_score:.3f}")

        # ── Phase 2: LLM reasoning ───────────────────────────
        # Build concise project/tech summary (NOT full text)
        project_techs = []
        for p in resume.projects[:3]:   # limit to top 3 projects
            project_techs.extend(p.technologies)
        for e in resume.experience[:3]:
            project_techs.extend(e.technologies)
        project_summary = ", ".join(set(project_techs))[:200]  # cap length

        user_prompt = SKILL_MATCHING_USER.format(
            jd_title=jd.title,
            required_skills=", ".join(jd.required_skills[:15]),
            preferred_skills=", ".join(jd.preferred_skills[:10]),
            min_exp=jd.min_experience_years,
            seniority=jd.seniority_level,
            candidate_name=resume.candidate_name,
            candidate_skills=", ".join(resume.skills[:20]),
            candidate_exp=resume.total_experience_years,
            candidate_projects=project_summary,
            semantic_score=semantic_score,
        )

        result_dict = call_llm_json(SKILL_MATCHING_SYSTEM, user_prompt)
        if "error" in result_dict:
            logger.error(f"Skill matching LLM error: {result_dict}")
            return self._fallback_result(resume, semantic_score)

        # ── Build validated result ───────────────────────────
        try:
            # Map recommendation string to enum
            rec_str = result_dict.get("recommendation", "Weak Match")
            try:
                recommendation = RecommendationTier(rec_str)
            except ValueError:
                recommendation = self._score_to_tier(
                    result_dict.get("resume_match_score", semantic_score)
                )

            match_result = ResumeMatchResult(
                candidate_name=resume.candidate_name,
                resume_match_score=result_dict.get("resume_match_score", semantic_score),
                matching_skills=result_dict.get("matching_skills", []),
                missing_skills=result_dict.get("missing_skills", []),
                transferable_skills=result_dict.get("transferable_skills", []),
                strong_areas=result_dict.get("strong_areas", []),
                experience_alignment=result_dict.get("experience_alignment", ""),
                recommendation=recommendation,
            )
            logger.info(
                f"Match result: {resume.candidate_name} → "
                f"score={match_result.resume_match_score:.2f} | {match_result.recommendation}"
            )
            return match_result

        except Exception as e:
            logger.error(f"Pydantic validation error in skill matching: {e}")
            return self._fallback_result(resume, semantic_score)

    def rank_candidates(
        self, resumes: List[ParsedResume], jd: JobDescription
    ) -> List[ResumeMatchResult]:
        """
        Rank a list of candidates against a JD.
        Returns list sorted by resume_match_score descending.
        """
        results = []
        for resume in resumes:
            result = self.match(resume, jd)
            results.append(result)
        results.sort(key=lambda r: r.resume_match_score, reverse=True)
        return results

    def rank_all_candidates(
        self, resumes: List[ParsedResume], jd: JobDescription
    ) -> List[ResumeMatchResult]:
        """Compatibility wrapper used by the Streamlit UI."""
        return self.rank_candidates(resumes, jd)

    def shortlist(self, ranked: List[ResumeMatchResult]) -> List[ResumeMatchResult]:
        """
        Return only Strong Match and Moderate Match candidates.
        """
        return [r for r in ranked if r.recommendation != RecommendationTier.WEAK_MATCH]

    def get_shortlisted(self, ranked: List[ResumeMatchResult]) -> List[ResumeMatchResult]:
        """Compatibility wrapper used by the Streamlit UI."""
        return self.shortlist(ranked)

    # ── Private helpers ──────────────────────────────────────

    def _compute_semantic_similarity(self, resume: ParsedResume, jd: JobDescription) -> float:
        """
        Embed a compact candidate profile and JD required-skills text,
        then compute cosine similarity.

        Uses local model — zero API cost.
        """
        # Candidate text: skills + brief experience titles
        exp_titles = [e.title for e in resume.experience[:3]]
        candidate_text = " ".join(resume.skills + exp_titles)

        # JD text: required + preferred skills + title
        jd_text = jd.title + " " + " ".join(jd.required_skills + jd.preferred_skills)

        if not candidate_text.strip() or not jd_text.strip():
            return 0.0

        c_vec = embed_text(candidate_text)
        j_vec = embed_text(jd_text)
        return cosine_similarity(c_vec, j_vec)

    def _score_to_tier(self, score: float) -> RecommendationTier:
        if score >= STRONG_MATCH_THRESHOLD:
            return RecommendationTier.STRONG_MATCH
        elif score >= MODERATE_MATCH_THRESHOLD:
            return RecommendationTier.MODERATE_MATCH
        return RecommendationTier.WEAK_MATCH

    def _fallback_result(self, resume: ParsedResume, score: float) -> ResumeMatchResult:
        """Return a minimal result when LLM fails."""
        return ResumeMatchResult(
            candidate_name=resume.candidate_name,
            resume_match_score=score,
            recommendation=self._score_to_tier(score),
        )
