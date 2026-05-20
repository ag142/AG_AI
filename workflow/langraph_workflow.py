import logging
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from schemas import (
    AnswerEvaluation,
    CandidateMemory,
    FinalEvaluation,
    GeneratedQuestion,
    InterviewState,
    JobDescription,
    ParsedResume,
    ResumeMatchResult,
)

logger = logging.getLogger(__name__)


class Stage1State(TypedDict, total=False):
    jd_text: str
    resume_texts: list[str]
    resume_pdf_bytes: list[tuple[str, bytes]]
    existing_resumes: list[ParsedResume]
    jd: JobDescription | None
    parsed_resumes: list[ParsedResume]
    all_resumes: list[ParsedResume]
    match_results: list[ResumeMatchResult]
    shortlisted: list[ResumeMatchResult]
    messages: list[str]
    error_message: str | None


class InterviewStartState(TypedDict, total=False):
    candidate_name: str
    resume: ParsedResume
    jd: JobDescription
    resume_match_score: float
    interview_state: InterviewState | None
    messages: list[str]
    error_message: str | None


class QuestionState(TypedDict, total=False):
    interview_state: InterviewState
    resume: ParsedResume
    jd: JobDescription
    question: GeneratedQuestion | None
    interview_complete: bool
    messages: list[str]
    error_message: str | None


class AnswerState(TypedDict, total=False):
    candidate_name: str
    interview_state: InterviewState
    question: GeneratedQuestion
    answer: str
    updated_state: InterviewState | None
    evaluation: AnswerEvaluation | None
    messages: list[str]
    error_message: str | None


class FinalEvaluationState(TypedDict, total=False):
    candidate_name: str
    interview_state: InterviewState
    match_result: ResumeMatchResult
    jd_title: str
    memory: CandidateMemory | None
    final_evaluation: FinalEvaluation | None
    messages: list[str]
    error_message: str | None


class RecruiterChatState(TypedDict, total=False):
    query: str
    candidate_summary: str
    policy_context: str
    response: str
    error_message: str | None


class RecruitmentWorkflow:
    """LangGraph workflow router for recruitment actions.

    Streamlit remains responsible for collecting input and displaying output.
    This class owns the orchestration and agent routing.
    """

    def __init__(self, agents: dict[str, Any]):
        self.agents = agents
        self.stage1_graph = self._build_stage1_graph()
        self.interview_start_graph = self._build_interview_start_graph()
        self.question_graph = self._build_question_graph()
        self.answer_graph = self._build_answer_graph()
        self.final_evaluation_graph = self._build_final_evaluation_graph()
        self.recruiter_chat_graph = self._build_recruiter_chat_graph()

    def run_stage1(
        self,
        jd_text: str,
        resume_texts: list[str] | None = None,
        resume_pdf_bytes: list[tuple[str, bytes]] | None = None,
        existing_resumes: list[ParsedResume] | None = None,
    ) -> Stage1State:
        return self.stage1_graph.invoke(
            {
                "jd_text": jd_text,
                "resume_texts": resume_texts or [],
                "resume_pdf_bytes": resume_pdf_bytes or [],
                "existing_resumes": existing_resumes or [],
                "jd": None,
                "parsed_resumes": [],
                "all_resumes": [],
                "match_results": [],
                "shortlisted": [],
                "messages": [],
                "error_message": None,
            }
        )

    def start_interview(
        self,
        candidate_name: str,
        resume: ParsedResume,
        jd: JobDescription,
        resume_match_score: float,
    ) -> InterviewStartState:
        return self.interview_start_graph.invoke(
            {
                "candidate_name": candidate_name,
                "resume": resume,
                "jd": jd,
                "resume_match_score": resume_match_score,
                "interview_state": None,
                "messages": [],
                "error_message": None,
            }
        )

    def generate_next_question(
        self,
        interview_state: InterviewState,
        resume: ParsedResume,
        jd: JobDescription,
    ) -> QuestionState:
        return self.question_graph.invoke(
            {
                "interview_state": interview_state,
                "resume": resume,
                "jd": jd,
                "question": None,
                "interview_complete": False,
                "messages": [],
                "error_message": None,
            }
        )

    def submit_answer(
        self,
        candidate_name: str,
        interview_state: InterviewState,
        question: GeneratedQuestion,
        answer: str,
    ) -> AnswerState:
        return self.answer_graph.invoke(
            {
                "candidate_name": candidate_name,
                "interview_state": interview_state,
                "question": question,
                "answer": answer,
                "updated_state": None,
                "evaluation": None,
                "messages": [],
                "error_message": None,
            }
        )

    def generate_final_evaluation(
        self,
        candidate_name: str,
        interview_state: InterviewState,
        match_result: ResumeMatchResult,
        jd_title: str,
    ) -> FinalEvaluationState:
        return self.final_evaluation_graph.invoke(
            {
                "candidate_name": candidate_name,
                "interview_state": interview_state,
                "match_result": match_result,
                "jd_title": jd_title,
                "memory": None,
                "final_evaluation": None,
                "messages": [],
                "error_message": None,
            }
        )

    def recruiter_chat(self, query: str, candidate_summary: str) -> RecruiterChatState:
        return self.recruiter_chat_graph.invoke(
            {
                "query": query,
                "candidate_summary": candidate_summary,
                "policy_context": "",
                "response": "",
                "error_message": None,
            }
        )

    def rank_final(self, evaluations: list[FinalEvaluation]) -> list[FinalEvaluation]:
        return self.agents["evaluator"].rank_final(evaluations)

    def _build_stage1_graph(self):
        graph = StateGraph(Stage1State)
        graph.add_node("parse_jd", self._parse_jd)
        graph.add_node("parse_resumes", self._parse_resumes)
        graph.add_node("merge_resumes", self._merge_resumes)
        graph.add_node("rank_candidates", self._rank_candidates)
        graph.add_edge(START, "parse_jd")
        graph.add_edge("parse_jd", "parse_resumes")
        graph.add_edge("parse_resumes", "merge_resumes")
        graph.add_edge("merge_resumes", "rank_candidates")
        graph.add_edge("rank_candidates", END)
        return graph.compile()

    def _build_interview_start_graph(self):
        graph = StateGraph(InterviewStartState)
        graph.add_node("initialize_interview", self._initialize_interview)
        graph.add_edge(START, "initialize_interview")
        graph.add_edge("initialize_interview", END)
        return graph.compile()

    def _build_question_graph(self):
        graph = StateGraph(QuestionState)
        graph.add_node("generate_question", self._generate_question)
        graph.add_edge(START, "generate_question")
        graph.add_edge("generate_question", END)
        return graph.compile()

    def _build_answer_graph(self):
        graph = StateGraph(AnswerState)
        graph.add_node("evaluate_answer", self._evaluate_answer)
        graph.add_node("update_memory", self._update_memory)
        graph.add_edge(START, "evaluate_answer")
        graph.add_edge("evaluate_answer", "update_memory")
        graph.add_edge("update_memory", END)
        return graph.compile()

    def _build_final_evaluation_graph(self):
        graph = StateGraph(FinalEvaluationState)
        graph.add_node("finalize_memory", self._finalize_memory)
        graph.add_node("evaluate_candidate", self._evaluate_candidate)
        graph.add_edge(START, "finalize_memory")
        graph.add_edge("finalize_memory", "evaluate_candidate")
        graph.add_edge("evaluate_candidate", END)
        return graph.compile()

    def _build_recruiter_chat_graph(self):
        graph = StateGraph(RecruiterChatState)
        graph.add_node("guard_input", self._guard_chat_input)
        graph.add_node("retrieve_policy", self._retrieve_policy)
        graph.add_node("generate_response", self._generate_chat_response)
        graph.add_edge(START, "guard_input")
        graph.add_conditional_edges(
            "guard_input",
            self._route_chat_after_guard,
            {"retrieve_policy": "retrieve_policy", "end": END},
        )
        graph.add_edge("retrieve_policy", "generate_response")
        graph.add_edge("generate_response", END)
        return graph.compile()

    def _parse_jd(self, state: Stage1State) -> dict:
        jd_text = state.get("jd_text", "")
        if not jd_text.strip():
            return {"error_message": "Please enter a job description first."}

        from prompt.templates import JD_PARSER_SYSTEM, JD_PARSER_USER
        from tools.llm_client import call_llm_json

        jd_dict = call_llm_json(JD_PARSER_SYSTEM, JD_PARSER_USER.format(jd_text=jd_text[:2000]))
        if "error" in jd_dict:
            jd = JobDescription(title="Software Engineer", raw_text=jd_text)
        else:
            jd = JobDescription(
                title=jd_dict.get("title", "Software Engineer"),
                company=jd_dict.get("company", ""),
                required_skills=jd_dict.get("required_skills", []),
                preferred_skills=jd_dict.get("preferred_skills", []),
                responsibilities=jd_dict.get("responsibilities", []),
                min_experience_years=float(jd_dict.get("min_experience_years", 0)),
                seniority_level=jd_dict.get("seniority_level", "mid"),
                role_summary=jd_dict.get("role_summary", ""),
                raw_text=jd_text,
            )
        return {"jd": jd, "messages": state.get("messages", []) + [f"JD parsed: {jd.title}"]}

    def _parse_resumes(self, state: Stage1State) -> dict:
        if state.get("error_message"):
            return {}

        parser = self.agents["resume_parser"]
        parsed_resumes: list[ParsedResume] = []
        messages = state.get("messages", [])

        for text in state.get("resume_texts", []):
            if text.strip():
                resume = parser.parse_from_text(text)
                parsed_resumes.append(resume)
                messages.append(f"Parsed text resume: {resume.candidate_name}")

        for filename, content in state.get("resume_pdf_bytes", []):
            if content:
                resume = parser.parse(content)
                parsed_resumes.append(resume)
                messages.append(f"Parsed PDF {filename}: {resume.candidate_name}")

        if not parsed_resumes and not state.get("existing_resumes", []):
            return {"error_message": "No resumes to process.", "messages": messages}

        return {"parsed_resumes": parsed_resumes, "messages": messages}

    def _merge_resumes(self, state: Stage1State) -> dict:
        if state.get("error_message"):
            return {}

        merged: list[ParsedResume] = []
        seen: set[str] = set()
        for resume in state.get("existing_resumes", []) + state.get("parsed_resumes", []):
            key = resume.candidate_name.strip().lower()
            if key and key not in seen:
                seen.add(key)
                merged.append(resume)

        return {
            "all_resumes": merged,
            "messages": state.get("messages", []) + [f"Prepared {len(merged)} candidate(s)."],
        }

    def _rank_candidates(self, state: Stage1State) -> dict:
        if state.get("error_message"):
            return {}

        jd = state.get("jd")
        resumes = state.get("all_resumes", [])
        if jd is None:
            return {"error_message": "Job description could not be parsed."}
        if not resumes:
            return {"error_message": "No resumes to rank."}

        matcher = self.agents["skill_matcher"]
        results = matcher.rank_all_candidates(resumes, jd)
        shortlisted = matcher.get_shortlisted(results)
        return {
            "match_results": results,
            "shortlisted": shortlisted,
            "messages": state.get("messages", [])
            + [f"Ranked {len(results)} candidate(s); {len(shortlisted)} shortlisted."],
        }

    def _initialize_interview(self, state: InterviewStartState) -> dict:
        memory = self.agents["memory"]
        interviewer = self.agents["interviewer"]
        memory.initialize_candidate(state["candidate_name"], state.get("resume_match_score", 0.0))
        interview_state = interviewer.start_interview(state["resume"], state["jd"])
        return {
            "interview_state": interview_state,
            "messages": state.get("messages", []) + ["Interview initialized."],
        }

    def _generate_question(self, state: QuestionState) -> dict:
        question = self.agents["interviewer"].get_next_question(
            state["interview_state"],
            state["resume"],
            state["jd"],
        )
        if question is None:
            state["interview_state"].interview_complete = True
            return {"question": None, "interview_complete": True}
        return {"question": question, "interview_complete": False}

    def _evaluate_answer(self, state: AnswerState) -> dict:
        updated_state, evaluation = self.agents["interviewer"].process_answer(
            state["interview_state"],
            state["question"],
            state["answer"],
        )
        return {"updated_state": updated_state, "evaluation": evaluation}

    def _update_memory(self, state: AnswerState) -> dict:
        if state.get("updated_state") and state.get("evaluation"):
            self.agents["memory"].update_from_answer(
                state["candidate_name"],
                state["updated_state"],
                state["evaluation"],
            )
        return {"messages": state.get("messages", []) + ["Answer evaluated and memory updated."]}

    def _finalize_memory(self, state: FinalEvaluationState) -> dict:
        memory = self.agents["memory"].finalize_interview(
            state["candidate_name"],
            state["interview_state"],
        )
        return {"memory": memory}

    def _evaluate_candidate(self, state: FinalEvaluationState) -> dict:
        memory = state.get("memory")
        if memory is None:
            return {"error_message": "Candidate memory is missing."}
        evaluation = self.agents["evaluator"].evaluate(
            memory,
            state["match_result"],
            state["jd_title"],
        )
        return {"final_evaluation": evaluation}

    def _guard_chat_input(self, state: RecruiterChatState) -> dict:
        from tools.llm_client import is_injection_attempt

        if is_injection_attempt(state.get("query", "")):
            return {
                "error_message": "Prompt injection attempt detected.",
                "response": "I detected an attempt to manipulate my responses. Please ask genuine questions about the recruitment process.",
            }
        return {}

    def _route_chat_after_guard(self, state: RecruiterChatState) -> str:
        return "end" if state.get("error_message") else "retrieve_policy"

    def _retrieve_policy(self, state: RecruiterChatState) -> dict:
        rag_result = self.agents["rag"].retrieve(state["query"], top_k=2)
        policy_context = "\n".join(rag_result.documents) if rag_result.documents else "No specific policy found."
        return {"policy_context": policy_context}

    def _generate_chat_response(self, state: RecruiterChatState) -> dict:
        from prompt.templates import RECRUITER_CHAT_SYSTEM, RECRUITER_CHAT_USER
        from tools.llm_client import call_llm

        response = call_llm(
            RECRUITER_CHAT_SYSTEM,
            RECRUITER_CHAT_USER.format(
                query=state["query"],
                candidate_data=state.get("candidate_summary", "")[:1000],
                policy_context=state.get("policy_context", "")[:500],
            ),
            temperature=0.3,
        )
        return {"response": response}
