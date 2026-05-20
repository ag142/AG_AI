import logging
from typing import Dict, List

from schemas import AnswerEvaluation, CandidateMemory, InterviewState

logger = logging.getLogger(__name__)


class MemoryAgent:
    """Stores concise interview memory per candidate for final evaluation."""

    def __init__(self):
        self._memories: Dict[str, CandidateMemory] = {}
        self._answer_scores: Dict[str, List[AnswerEvaluation]] = {}

    def initialize_candidate(self, candidate_name: str, resume_match_score: float = 0.0) -> CandidateMemory:
        memory = CandidateMemory(
            candidate_name=candidate_name,
            resume_match_score=resume_match_score,
        )
        self._memories[candidate_name] = memory
        self._answer_scores[candidate_name] = []
        return memory

    def update_from_answer(
        self,
        candidate_name: str,
        state: InterviewState,
        evaluation: AnswerEvaluation,
    ) -> CandidateMemory:
        memory = self._memories.get(candidate_name)
        if memory is None:
            memory = self.initialize_candidate(candidate_name)

        self._answer_scores.setdefault(candidate_name, []).append(evaluation)

        if state.current_skill and state.current_skill not in memory.topics_covered:
            memory.topics_covered.append(state.current_skill)

        memory.validated_skills = list(dict.fromkeys(state.validated_skills))
        memory.weak_skills = self._weak_skills_from_scores(candidate_name, state)
        memory.question_count = state.questions_asked
        memory.interview_score = self._average_score(candidate_name, "technical_score")
        memory.interview_summary = self._build_summary(memory, state)

        self._memories[candidate_name] = memory
        return memory

    def finalize_interview(self, candidate_name: str, state: InterviewState) -> CandidateMemory:
        memory = self._memories.get(candidate_name)
        if memory is None:
            memory = self.initialize_candidate(candidate_name)

        memory.validated_skills = list(dict.fromkeys(state.validated_skills))
        memory.weak_skills = self._weak_skills_from_scores(candidate_name, state)
        memory.question_count = state.questions_asked
        memory.interview_score = self._average_score(candidate_name, "technical_score")
        memory.interview_summary = self._build_summary(memory, state, final=True)
        self._memories[candidate_name] = memory
        return memory

    def get_memory(self, candidate_name: str) -> CandidateMemory | None:
        return self._memories.get(candidate_name)

    def _average_score(self, candidate_name: str, field_name: str) -> float:
        scores = self._answer_scores.get(candidate_name, [])
        if not scores:
            return 0.5
        values = [float(getattr(score, field_name, 0.5)) for score in scores]
        return round(sum(values) / len(values), 4)

    def _weak_skills_from_scores(self, candidate_name: str, state: InterviewState) -> List[str]:
        scores = self._answer_scores.get(candidate_name, [])
        weak_skills = []
        if scores and scores[-1].technical_score < 0.5 and state.current_skill:
            weak_skills.append(state.current_skill)
        return list(dict.fromkeys(weak_skills))

    def _build_summary(
        self,
        memory: CandidateMemory,
        state: InterviewState,
        final: bool = False,
    ) -> str:
        status = "completed" if final or state.interview_complete else "in progress"
        validated = ", ".join(memory.validated_skills) or "no skills fully validated yet"
        weak = ", ".join(memory.weak_skills) or "no major weak areas recorded"
        return (
            f"Interview {status} after {memory.question_count} question(s). "
            f"Validated skills: {validated}. Areas to review: {weak}. "
            f"Latest confidence estimate: {state.confidence_score:.0%}."
        )
