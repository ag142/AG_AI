# ================================================================
# agents/interview_agent.py - Interview Agent
#
# WHAT IT DOES:
# Conducts a structured, bounded AI interview that:
# - Generates adaptive questions based on candidate skills + JD
# - Tracks interview state (how many questions asked, topics covered)
# - Evaluates each answer and decides follow-up action
# - Stops intelligently (never goes on forever)
# - Detects duplicate questions (never repeats itself)
#
# KEY DESIGN:
# The InterviewState object is the "brain" of the interview.
# It tracks everything needed to decide what to do next.
# ================================================================

import hashlib
import logging
from typing import List, Optional, Tuple

from schemas import (
    ParsedResume, JobDescription, InterviewState, 
    GeneratedQuestion, AnswerEvaluation, FollowUpDecision, QuestionType
)
from tools.llm_client import call_llm_json
from prompt.templates import (
    INTERVIEW_QUESTION_SYSTEM, INTERVIEW_QUESTION_USER,
    FOLLOWUP_DECISION_SYSTEM, FOLLOWUP_DECISION_USER
)
from config import settings

logger = logging.getLogger(__name__)


class InterviewAgent:
    """
    Conducts structured AI interviews.
    
    Usage:
        agent = InterviewAgent()
        state = agent.start_interview(resume, jd)
        
        question = agent.get_next_question(state)
        state = agent.process_answer(state, question, "candidate's answer")
        # Repeat until state.interview_complete == True
    """
    
    def start_interview(self, resume: ParsedResume, jd: JobDescription) -> InterviewState:
        """
        Initialize interview state for a new candidate.
        Determines which skills to cover based on JD + candidate profile.
        """
        # Prioritize skills: required JD skills that candidate has or is missing
        required = jd.required_skills[:8]  # Focus on top 8 required skills
        
        # Filter to skills that are relevant to assess
        # Start with required skills that candidate listed (to validate depth)
        candidate_skill_set = set(s.lower() for s in resume.skills)
        
        # Skills to cover: JD required skills (whether candidate has them or not)
        skills_to_cover = []
        for skill in required:
            if skill.lower() in candidate_skill_set:
                skills_to_cover.append(skill)  # Validate depth
        
        # Add missing critical skills (to assess knowledge gaps)
        for skill in required:
            if skill.lower() not in candidate_skill_set and len(skills_to_cover) < 5:
                skills_to_cover.append(skill)
        
        # Fallback if list is empty
        if not skills_to_cover:
            skills_to_cover = required[:3] if required else ["general technical skills"]
        
        state = InterviewState(
            candidate_name=resume.candidate_name,
            current_skill=skills_to_cover[0] if skills_to_cover else "general",
            pending_skills=skills_to_cover[1:],
            questions_asked=0,
            followups_used=0,
            validated_skills=[],
            confidence_score=0.5,
        )
        
        logger.info(f"Interview started for {resume.candidate_name} | Skills to cover: {skills_to_cover}")
        return state
    
    def get_next_question(
        self, 
        state: InterviewState, 
        resume: ParsedResume, 
        jd: JobDescription
    ) -> Optional[GeneratedQuestion]:
        """
        Generate the next interview question.
        Returns None if interview should conclude.
        """
        # Check if we've hit limits
        if self._should_conclude(state):
            state.interview_complete = True
            return None
        
        # Summarize last answer briefly (to save tokens - don't send full answer)
        last_answer_summary = ""
        if state.last_answer:
            # Take first 150 chars as summary
            last_answer_summary = state.last_answer[:150] + "..." if len(state.last_answer) > 150 else state.last_answer
        
        # Format previously asked questions (for duplicate detection prompt)
        asked_summary = self._format_asked_questions(state)
        
        result = call_llm_json(
            INTERVIEW_QUESTION_SYSTEM,
            INTERVIEW_QUESTION_USER.format(
                candidate_name=state.candidate_name,
                role_title=jd.title,
                seniority=jd.seniority_level,
                current_skill=state.current_skill,
                questions_asked=state.questions_asked,
                max_questions=settings.MAX_TOTAL_QUESTIONS,
                followups_used=state.followups_used,
                max_followups=settings.MAX_FOLLOWUPS_PER_TOPIC,
                asked_questions=asked_summary,
                validated_skills=", ".join(state.validated_skills) or "None yet",
                pending_skills=", ".join(state.pending_skills) or "None",
                last_question=state.last_question or "None",
                last_answer_summary=last_answer_summary or "None",
            )
        )
        
        if "error" in result:
            logger.error(f"Question generation failed: {result}")
            return None
        
        try:
            question = GeneratedQuestion(
                question_text=result.get("question_text", "Can you tell me about your experience?"),
                question_type=QuestionType(result.get("question_type", "conceptual")),
                target_skill=result.get("target_skill", state.current_skill),
                difficulty=int(result.get("difficulty", 3)),
                is_followup=bool(result.get("is_followup", False)),
            )
        except Exception as e:
            logger.error(f"Question schema error: {e}")
            question = GeneratedQuestion(
                question_text=result.get("question_text", "Tell me about your experience with " + state.current_skill),
                question_type=QuestionType.CONCEPTUAL,
                target_skill=state.current_skill,
            )
        
        # Duplicate detection: hash the question to check if similar was asked
        q_hash = self._question_hash(question.question_text)
        if q_hash in state.asked_question_hashes:
            logger.warning(f"Duplicate question detected! Skipping.")
            # Try to move to next skill instead
            return self._force_next_skill_question(state, resume, jd)
        
        # Update state
        state.last_question = question.question_text
        state.asked_question_hashes.append(q_hash)
        state.questions_asked += 1
        
        if question.is_followup:
            state.followups_used += 1
        
        logger.info(f"Question {state.questions_asked}: [{question.question_type}] {question.question_text[:60]}...")
        return question
    
    def process_answer(
        self, 
        state: InterviewState, 
        question: GeneratedQuestion,
        answer: str
    ) -> Tuple[InterviewState, AnswerEvaluation]:
        """
        Process a candidate's answer and update interview state.
        
        Returns:
            Updated state + evaluation of the answer
        """
        state.last_answer = answer
        
        # Have LLM evaluate the answer
        eval_result = call_llm_json(
            FOLLOWUP_DECISION_SYSTEM,
            FOLLOWUP_DECISION_USER.format(
                question=question.question_text,
                answer=answer,
                questions_asked=state.questions_asked,
                max_questions=settings.MAX_TOTAL_QUESTIONS,
                followups_used=state.followups_used,
                max_followups=settings.MAX_FOLLOWUPS_PER_TOPIC,
                pending_skills=", ".join(state.pending_skills) or "None",
            )
        )
        
        # Build evaluation object
        try:
            evaluation = AnswerEvaluation(
                technical_score=float(eval_result.get("technical_score", 0.5)),
                reasoning_score=float(eval_result.get("reasoning_score", 0.5)),
                communication_score=float(eval_result.get("communication_score", 0.5)),
                confidence_estimate=float(eval_result.get("confidence_estimate", 0.5)),
                follow_up_decision=FollowUpDecision(
                    eval_result.get("follow_up_decision", "next_skill")
                ),
                notes=eval_result.get("notes", ""),
            )
        except Exception as e:
            logger.error(f"Evaluation schema error: {e}")
            evaluation = AnswerEvaluation(
                technical_score=0.5,
                reasoning_score=0.5,
                communication_score=0.5,
                confidence_estimate=0.5,
            )
        
        # Update confidence score (running average)
        state.confidence_score = (state.confidence_score + evaluation.confidence_estimate) / 2
        
        # Act on the follow-up decision
        decision = evaluation.follow_up_decision
        
        if decision == FollowUpDecision.CONCLUDE or self._should_conclude(state):
            state.interview_complete = True
            logger.info("Interview concluded.")
            
        elif decision == FollowUpDecision.NEXT_SKILL or state.followups_used >= settings.MAX_FOLLOWUPS_PER_TOPIC:
            # Current skill validated, move to next
            state.validated_skills.append(state.current_skill)
            if state.pending_skills:
                state.current_skill = state.pending_skills.pop(0)
                state.followups_used = 0  # Reset follow-up counter for new skill
                logger.info(f"Moving to next skill: {state.current_skill}")
            else:
                state.interview_complete = True
                logger.info("All skills covered - interview complete.")
        
        # For clarification/deeper: stay on current skill (followups_used already incremented)
        
        return state, evaluation
    
    def _should_conclude(self, state: InterviewState) -> bool:
        """Check if we've hit any interview limit"""
        if state.interview_complete:
            return True
        if state.questions_asked >= settings.MAX_TOTAL_QUESTIONS:
            logger.info(f"Max questions ({settings.MAX_TOTAL_QUESTIONS}) reached.")
            return True
        if not state.current_skill and not state.pending_skills:
            logger.info("All skills covered.")
            return True
        return False
    
    def _question_hash(self, question_text: str) -> int:
        """Create a simple hash for duplicate detection"""
        # Hash first 100 chars (captures the core question)
        return hash(question_text[:100].lower().strip())
    
    def _format_asked_questions(self, state: InterviewState) -> str:
        """Format list of asked questions for prompt (concise version)"""
        if not state.last_question:
            return "None"
        return f"Last: {state.last_question[:80]}..."
    
    def _force_next_skill_question(
        self, state: InterviewState, resume: ParsedResume, jd: JobDescription
    ) -> Optional[GeneratedQuestion]:
        """Force move to next skill when duplicate detected"""
        if state.pending_skills:
            state.current_skill = state.pending_skills.pop(0)
            state.followups_used = 0
        return self.get_next_question(state, resume, jd)
