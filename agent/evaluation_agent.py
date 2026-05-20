# ================================================================
# agents/evaluation_agent.py - Evaluation Agent (Stage 2)
#
# WHAT IT DOES:
# After the interview is complete, combines:
# - Resume match score (Stage 1)
# - Interview performance
# - Communication & reasoning quality
#
# Computes a FINAL weighted score and generates a hiring recommendation.
#
# WEIGHTS (configurable in .env):
# Resume    → 30%
# Interview → 40%
# Reasoning → 15%
# Communication → 10%
# Confidence → 5%
# ================================================================

import logging
from typing import List

from schemas import (
    FinalEvaluation, FinalRecommendation, CandidateMemory,
    ResumeMatchResult
)
from tools.llm_client import call_llm_json
from prompt.templates import FINAL_EVALUATION_SYSTEM, FINAL_EVALUATION_USER
from config import settings

logger = logging.getLogger(__name__)


class EvaluationAgent:
    """
    Generates final candidate evaluation after the interview.
    
    Usage:
        agent = EvaluationAgent()
        evaluation = agent.evaluate(memory, resume_match_result, jd_title)
    """
    
    def evaluate(
        self,
        memory: CandidateMemory,
        resume_result: ResumeMatchResult,
        jd_title: str,
    ) -> FinalEvaluation:
        """
        Generate final evaluation combining resume + interview scores.
        
        Args:
            memory: Candidate's interview memory (summarized)
            resume_result: Stage 1 resume match result
            jd_title: Job title for context
        
        Returns:
            FinalEvaluation with overall score and recommendation
        """
        logger.info(f"Evaluating {memory.candidate_name}...")
        
        # Call LLM for qualitative assessment
        eval_dict = call_llm_json(
            FINAL_EVALUATION_SYSTEM,
            FINAL_EVALUATION_USER.format(
                candidate_name=memory.candidate_name,
                role_title=jd_title,
                resume_score=resume_result.resume_match_score,
                interview_summary=memory.interview_summary,
                validated_skills=", ".join(memory.validated_skills) or "None",
                weak_skills=", ".join(memory.weak_skills) or "None",
                topics_covered=", ".join(memory.topics_covered) or "None",
                question_count=memory.question_count,
            )
        )
        
        if "error" in eval_dict:
            logger.error(f"Evaluation LLM failed for {memory.candidate_name}")
            return self._fallback_evaluation(memory, resume_result)
        
        # Extract scores from LLM response
        interview_score = float(eval_dict.get("interview_score", memory.interview_score))
        reasoning_score = float(eval_dict.get("reasoning_score", 0.5))
        communication_score = float(eval_dict.get("communication_score", 0.5))
        confidence_score_val = float(eval_dict.get("confidence_score", 0.5))
        
        # Compute final weighted score
        overall_score = self._compute_weighted_score(
            resume_score=resume_result.resume_match_score,
            interview_score=interview_score,
            reasoning_score=reasoning_score,
            communication_score=communication_score,
            confidence_score=confidence_score_val,
        )
        
        # Parse recommendation
        try:
            final_rec = FinalRecommendation(eval_dict.get("final_recommendation", "Maybe"))
        except ValueError:
            final_rec = self._score_to_recommendation(overall_score)
        
        evaluation = FinalEvaluation(
            candidate_name=memory.candidate_name,
            resume_score=resume_result.resume_match_score,
            interview_score=interview_score,
            reasoning_score=reasoning_score,
            communication_score=communication_score,
            confidence_score=confidence_score_val,
            overall_score=overall_score,
            strengths=eval_dict.get("strengths", []),
            weaknesses=eval_dict.get("weaknesses", []),
            interview_summary=eval_dict.get("interview_summary", memory.interview_summary),
            final_recommendation=final_rec,
        )
        
        logger.info(
            f"✅ Final evaluation: {memory.candidate_name} | "
            f"Overall: {overall_score:.2f} | {final_rec}"
        )
        return evaluation
    
    def rank_final(self, evaluations: List[FinalEvaluation]) -> List[FinalEvaluation]:
        """
        Sort candidates by overall score (highest first).
        This is the final ranking output.
        """
        return sorted(evaluations, key=lambda e: e.overall_score, reverse=True)
    
    def _compute_weighted_score(
        self,
        resume_score: float,
        interview_score: float,
        reasoning_score: float,
        communication_score: float,
        confidence_score: float,
    ) -> float:
        """
        Compute weighted final score.
        Weights come from config (configurable via .env file).
        """
        score = (
            resume_score        * settings.WEIGHT_RESUME        +
            interview_score     * settings.WEIGHT_INTERVIEW      +
            reasoning_score     * settings.WEIGHT_REASONING      +
            communication_score * settings.WEIGHT_COMMUNICATION  +
            confidence_score    * settings.WEIGHT_CONFIDENCE
        )
        # Clamp to [0, 1]
        return max(0.0, min(1.0, round(score, 4)))
    
    def _score_to_recommendation(self, score: float) -> FinalRecommendation:
        """Convert numeric score to recommendation"""
        if score >= 0.80:
            return FinalRecommendation.STRONG_HIRE
        elif score >= 0.65:
            return FinalRecommendation.HIRE
        elif score >= 0.50:
            return FinalRecommendation.MAYBE
        return FinalRecommendation.NO_HIRE
    
    def _fallback_evaluation(
        self, memory: CandidateMemory, resume_result: ResumeMatchResult
    ) -> FinalEvaluation:
        """Minimal evaluation when LLM fails"""
        overall = self._compute_weighted_score(
            resume_score=resume_result.resume_match_score,
            interview_score=memory.interview_score,
            reasoning_score=0.5,
            communication_score=0.5,
            confidence_score=0.5,
        )
        return FinalEvaluation(
            candidate_name=memory.candidate_name,
            resume_score=resume_result.resume_match_score,
            interview_score=memory.interview_score,
            reasoning_score=0.5,
            communication_score=0.5,
            confidence_score=0.5,
            overall_score=overall,
            final_recommendation=self._score_to_recommendation(overall),
        )
