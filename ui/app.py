import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import json

# ── Page config (must be FIRST Streamlit call) ──────────────
st.set_page_config(
    page_title="AI Recruitment Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1f2937;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #6b7280;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f9fafb;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }
    .score-high { color: #059669; font-weight: 700; font-size: 1.8rem; }
    .score-mid  { color: #d97706; font-weight: 700; font-size: 1.8rem; }
    .score-low  { color: #dc2626; font-weight: 700; font-size: 1.8rem; }
    .badge-strong { background:#d1fae5; color:#065f46; padding:4px 12px; border-radius:20px; font-size:0.85rem; }
    .badge-moderate { background:#fef3c7; color:#92400e; padding:4px 12px; border-radius:20px; font-size:0.85rem; }
    .badge-weak { background:#fee2e2; color:#991b1b; padding:4px 12px; border-radius:20px; font-size:0.85rem; }
    .question-box {
        background: #eff6ff;
        border-left: 4px solid #3b82f6;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .info-box {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ================================================================
# SESSION STATE INITIALIZATION
# st.session_state persists data across page interactions
# ================================================================

def init_session_state():
    defaults = {
        "page": "home",
        "resumes": [],           # List of ParsedResume objects
        "jd": None,              # JobDescription object
        "jd_text": "",
        "match_results": [],     # List of ResumeMatchResult (Stage 1)
        "shortlisted": [],       # Shortlisted candidates
        "interview_states": {},  # candidate_name → InterviewState
        "current_interview_candidate": None,
        "interview_questions": {},   # candidate → list of (question, answer)
        "final_evaluations": [],     # List of FinalEvaluation
        "agents_initialized": False,
        "rag_indexed": False,
        "chat_history": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()


# ================================================================
# AGENT INITIALIZATION (lazy - only when needed)
# ================================================================

@st.cache_resource
def get_agents():
    """
    Initialize all agents once and cache them.
    @st.cache_resource means this runs only ONCE per session.
    """
    from agent.resume_parser_agent import ResumeParserAgent
    from agent.skill_matching_agent import SkillMatchingAgent
    from agent.interview_agent import InterviewAgent
    from agent.evaluation_agent import EvaluationAgent
    from agent.memory_agent import MemoryAgent
    from agent.rag_agent import RAGAgent
    from data.sample_data import get_all_policy_texts, get_all_policy_sources

    agents = {
        "resume_parser": ResumeParserAgent(),
        "skill_matcher": SkillMatchingAgent(),
        "interviewer": InterviewAgent(),
        "evaluator": EvaluationAgent(),
        "memory": MemoryAgent(),
        "rag": RAGAgent(),
    }

    # Index hiring policies into RAG
    rag = agents["rag"]
    if rag.get_document_count() == 0:
        rag.index_documents(get_all_policy_texts(), get_all_policy_sources())

    return agents


@st.cache_resource
def get_workflow():
    """Initialize the LangGraph workflow router once per Streamlit session."""
    from workflow.langraph_workflow import RecruitmentWorkflow

    return RecruitmentWorkflow(get_agents())


# ================================================================
# SIDEBAR NAVIGATION
# ================================================================

def render_sidebar():
    with st.sidebar:
        st.markdown("## 🤖 AI Recruitment")
        st.markdown("---")

        pages = {
            "home":       ("🏠", "Home"),
            "upload":     ("📄", "Upload Resumes"),
            "dashboard":  ("📊", "Candidate Dashboard"),
            "interview":  ("🎤", "Interview Console"),
            "rankings":   ("🏆", "Final Rankings"),
        }

        for page_key, (icon, label) in pages.items():
            active = "**" if st.session_state.page == page_key else ""
            if st.button(f"{icon} {active}{label}{active}", key=f"nav_{page_key}", use_container_width=True):
                st.session_state.page = page_key
                st.rerun()

        st.markdown("---")

        # Quick stats
        st.markdown("### 📈 Session Stats")
        st.metric("Resumes Loaded", len(st.session_state.resumes))
        st.metric("Shortlisted", len(st.session_state.shortlisted))
        st.metric("Interviews Done",
                  sum(1 for s in st.session_state.interview_states.values()
                      if getattr(s, 'interview_complete', False)))

        # Token usage
        try:
            from tools.llm_client import get_token_usage
            usage = get_token_usage()
            st.markdown("### 🪙 Token Usage")
            st.caption(f"Prompt: {usage['prompt_tokens']:,}")
            st.caption(f"Completion: {usage['completion_tokens']:,}")
            st.caption(f"API Calls: {usage['total_calls']}")
        except Exception:
            pass


# ================================================================
# PAGE 1: HOME
# ================================================================

def page_home():
    st.markdown('<div class="main-header">🤖 AI Recruitment Platform</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Multi-Agent Interview Intelligence | Powered by Groq + LangGraph</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**🎯 What it does**\n\nAutomatically parses resumes, ranks candidates semantically, conducts AI interviews, and generates hiring recommendations — all with free tools.")
    with col2:
        st.success("**🆓 100% Free Stack**\n\nGroq API (free tier) + local embeddings + ChromaDB + LangGraph. No paid APIs needed.")
    with col3:
        st.warning("**📚 Learn GenAI**\n\nSee RAG, LangGraph, multi-agent systems, prompt engineering, and Pydantic in action.")

    st.markdown("---")
    st.markdown("## 🗺️ How It Works")

    flow_cols = st.columns(6)
    steps = [
        ("📄", "1. Upload", "Resume PDFs + Job Description"),
        ("🔍", "2. Parse", "Extract skills, experience, education"),
        ("🎯", "3. Match", "Semantic skill matching + Stage 1 ranking"),
        ("🎤", "4. Interview", "Adaptive AI interview (bounded, contextual)"),
        ("📊", "5. Evaluate", "Score reasoning, communication, tech depth"),
        ("🏆", "6. Rank", "Final weighted score + hiring recommendation"),
    ]
    for col, (icon, title, desc) in zip(flow_cols, steps):
        with col:
            st.markdown(f"### {icon}")
            st.markdown(f"**{title}**")
            st.caption(desc)

   

    # Quick demo button
    st.markdown("---")
    if st.button("🚀 Load Sample Data & Start Demo", type="primary", use_container_width=True):
        _load_sample_data()


def _load_sample_data():
    """Load sample resumes and JD for demo"""
    with st.spinner("Loading sample data and parsing resumes..."):
        try:
            workflow = get_workflow()
            from data.sample_data import (
                SAMPLE_RESUME_ALICE, SAMPLE_RESUME_BOB,
                SAMPLE_RESUME_CAROL, SAMPLE_JD_GENAI_ENGINEER
            )

            st.session_state.jd_text = SAMPLE_JD_GENAI_ENGINEER

            result = workflow.run_stage1(
                jd_text=SAMPLE_JD_GENAI_ENGINEER,
                resume_texts=[SAMPLE_RESUME_ALICE, SAMPLE_RESUME_BOB, SAMPLE_RESUME_CAROL],
            )
            if result.get("error_message"):
                st.error(result["error_message"])
                return

            st.session_state.resumes = result.get("all_resumes", [])
            st.session_state.jd = result.get("jd")
            st.session_state.match_results = result.get("match_results", [])
            st.session_state.shortlisted = result.get("shortlisted", [])

            st.success(f"✅ Loaded {len(st.session_state.resumes)} candidates! Go to **Candidate Dashboard** to see rankings.")
            st.session_state.page = "dashboard"
            st.rerun()

        except Exception as e:
            st.error(f"Error loading sample data: {e}")
            st.exception(e)


# ================================================================
# PAGE 2: RESUME UPLOAD
# ================================================================

def page_upload():
    st.markdown('<div class="main-header">📄 Upload Resumes & Job Description</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])

    # ── JD Input ────────────────────────────────────────────
    with col1:
        st.markdown("### 📋 Job Description")
        jd_input = st.text_area(
            "Paste job description here",
            value=st.session_state.jd_text,
            height=300,
            placeholder="Paste the full job description...",
            help="Include required skills, experience, responsibilities"
        )

        # Sample JD buttons
        st.caption("Or load a sample:")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("📱 GenAI Engineer JD"):
                from data.sample_data import SAMPLE_JD_GENAI_ENGINEER
                st.session_state.jd_text = SAMPLE_JD_GENAI_ENGINEER
                st.rerun()
        with c2:
            if st.button("🔬 ML Engineer JD"):
                from data.sample_data import SAMPLE_JD_ML_ENGINEER
                st.session_state.jd_text = SAMPLE_JD_ML_ENGINEER
                st.rerun()

    # ── Resume Input ─────────────────────────────────────────
    with col2:
        st.markdown("### 👤 Candidate Resumes")

        tab1, tab2 = st.tabs(["📁 Upload PDF", "✏️ Paste Text"])

        with tab1:
            uploaded_files = st.file_uploader(
                "Upload PDF resumes",
                type=["pdf"],
                accept_multiple_files=True,
                help="Upload one or more PDF resume files"
            )

        with tab2:
            st.caption("Paste resume text (one candidate):")
            resume_text = st.text_area("Resume text", height=200, placeholder="Paste resume text here...")

            # Sample resume buttons
            st.caption("Or load a sample:")
            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                if st.button("Alice (Strong)"):
                    from data.sample_data import SAMPLE_RESUME_ALICE
                    st.session_state["_paste_text"] = SAMPLE_RESUME_ALICE
                    st.rerun()
            with rc2:
                if st.button("Bob (Moderate)"):
                    from data.sample_data import SAMPLE_RESUME_BOB
                    st.session_state["_paste_text"] = SAMPLE_RESUME_BOB
                    st.rerun()
            with rc3:
                if st.button("Carol (Fresh Grad)"):
                    from data.sample_data import SAMPLE_RESUME_CAROL
                    st.session_state["_paste_text"] = SAMPLE_RESUME_CAROL
                    st.rerun()

    st.markdown("---")

    # ── Process Button ───────────────────────────────────────
    if st.button("⚡ Parse & Rank All Candidates", type="primary", use_container_width=True):
        if not jd_input.strip():
            st.error("Please enter a job description first!")
            return

        workflow = get_workflow()
        st.session_state.jd_text = jd_input

        with st.status("Processing with LangGraph workflow...", expanded=True) as status:
            pdf_inputs = []
            if uploaded_files:
                for f in uploaded_files:
                    pdf_inputs.append((f.name, f.read()))

            paste = st.session_state.get("_paste_text", "") or resume_text
            resume_texts = [paste] if paste.strip() else []

            result = workflow.run_stage1(
                jd_text=jd_input,
                resume_texts=resume_texts,
                resume_pdf_bytes=pdf_inputs,
                existing_resumes=st.session_state.resumes,
            )

            for message in result.get("messages", []):
                st.write(f"✅ {message}")

            if result.get("error_message"):
                st.error(result["error_message"])
                return

            st.session_state.jd = result.get("jd")
            st.session_state.resumes = result.get("all_resumes", [])
            st.session_state.match_results = result.get("match_results", [])
            st.session_state.shortlisted = result.get("shortlisted", [])
            status.update(label="✅ Done!", state="complete")

        st.success(f"Processed {len(st.session_state.resumes)} candidates! "
                   f"{len(st.session_state.shortlisted)} shortlisted.")
        st.session_state.page = "dashboard"
        st.rerun()
        return

        if False:

            # Parse JD
            st.write("📋 Parsing job description...")
            from tools.llm_client import call_llm_json
            from prompt.templates import JD_PARSER_SYSTEM, JD_PARSER_USER
            from schemas import JobDescription
            jd_dict = call_llm_json(JD_PARSER_SYSTEM, JD_PARSER_USER.format(jd_text=jd_input[:2000]))
            st.session_state.jd = JobDescription(
                title=jd_dict.get("title", "Software Engineer"),
                required_skills=jd_dict.get("required_skills", []),
                preferred_skills=jd_dict.get("preferred_skills", []),
                min_experience_years=float(jd_dict.get("min_experience_years", 0)),
                seniority_level=jd_dict.get("seniority_level", "mid"),
                role_summary=jd_dict.get("role_summary", ""),
                raw_text=jd_input,
            )
            st.write(f"✅ JD parsed: **{st.session_state.jd.title}**")

            # Parse uploaded PDFs
            if uploaded_files:
                for f in uploaded_files:
                    st.write(f"📄 Parsing: {f.name}...")
                    resume = agents["resume_parser"].parse(f.read())
                    new_resumes.append(resume)
                    st.write(f"✅ Parsed: **{resume.candidate_name}**")

            # Parse pasted text
            paste = st.session_state.get("_paste_text", "") or resume_text
            if paste.strip():
                st.write("📝 Parsing pasted resume...")
                resume = agents["resume_parser"].parse_from_text(paste)
                new_resumes.append(resume)
                st.write(f"✅ Parsed: **{resume.candidate_name}**")

            # Keep existing + new
            existing_names = {r.candidate_name for r in st.session_state.resumes}
            for r in new_resumes:
                if r.candidate_name not in existing_names:
                    st.session_state.resumes.append(r)

            if not st.session_state.resumes:
                st.error("No resumes to process!")
                return

            # Stage 1 Ranking
            st.write(f"🎯 Ranking {len(st.session_state.resumes)} candidates...")
            results = agents["skill_matcher"].rank_all_candidates(
                st.session_state.resumes, st.session_state.jd
            )
            st.session_state.match_results = results
            st.session_state.shortlisted = agents["skill_matcher"].get_shortlisted(results)

            status.update(label="✅ Done!", state="complete")

        st.success(f"Processed {len(st.session_state.resumes)} candidates! "
                   f"{len(st.session_state.shortlisted)} shortlisted.")

        if st.button("View Dashboard →"):
            st.session_state.page = "dashboard"
            st.rerun()


# ================================================================
# PAGE 3: CANDIDATE DASHBOARD (Stage 1 Results)
# ================================================================

def page_dashboard():
    st.markdown('<div class="main-header">📊 Candidate Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Stage 1: Resume Ranking Results</div>', unsafe_allow_html=True)

    if not st.session_state.match_results:
        st.info("No candidates ranked yet. Go to **Upload Resumes** first.")
        if st.button("Go to Upload"):
            st.session_state.page = "upload"
            st.rerun()
        return

    jd = st.session_state.jd
    results = st.session_state.match_results

    # ── Summary cards ────────────────────────────────────────
    from schemas import RecommendationTier
    strong = sum(1 for r in results if r.recommendation == RecommendationTier.STRONG_MATCH)
    moderate = sum(1 for r in results if r.recommendation == RecommendationTier.MODERATE_MATCH)
    weak = sum(1 for r in results if r.recommendation == RecommendationTier.WEAK_MATCH)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Candidates", len(results))
    c2.metric("🟢 Strong Match", strong)
    c3.metric("🟡 Moderate Match", moderate)
    c4.metric("🔴 Weak Match", weak)

    if jd:
        st.info(f"**Role:** {jd.title} | **Required Skills:** {', '.join(jd.required_skills[:6])}")

    st.markdown("---")

    # ── Candidate cards ──────────────────────────────────────
    st.markdown("### 👥 Candidates (Sorted by Score)")

    for result in results:
        score = result.resume_match_score
        color_class = "score-high" if score >= 0.72 else ("score-mid" if score >= 0.50 else "score-low")
        badge_class = {
            RecommendationTier.STRONG_MATCH: "badge-strong",
            RecommendationTier.MODERATE_MATCH: "badge-moderate",
            RecommendationTier.WEAK_MATCH: "badge-weak",
        }[result.recommendation]

        with st.expander(
            f"{'🟢' if score >= 0.72 else '🟡' if score >= 0.50 else '🔴'} "
            f"{result.candidate_name} — Score: {score:.0%}",
            expanded=(score >= 0.72)
        ):
            col1, col2 = st.columns([2, 1])

            with col1:
                # Score bar
                st.progress(score, text=f"Match Score: {score:.0%}")
                st.markdown(f'<span class="{badge_class}">{result.recommendation.value}</span>', unsafe_allow_html=True)

                if result.experience_alignment:
                    st.caption(f"💼 {result.experience_alignment}")

                # Skills breakdown
                skill_c1, skill_c2, skill_c3 = st.columns(3)
                with skill_c1:
                    if result.matching_skills:
                        st.markdown("**✅ Matching Skills**")
                        for s in result.matching_skills[:6]:
                            st.markdown(f"• {s}")
                with skill_c2:
                    if result.missing_skills:
                        st.markdown("**❌ Missing Skills**")
                        for s in result.missing_skills[:4]:
                            st.markdown(f"• {s}")
                with skill_c3:
                    if result.transferable_skills:
                        st.markdown("**🔄 Transferable**")
                        for s in result.transferable_skills[:4]:
                            st.markdown(f"• {s}")

            with col2:
                if result.strong_areas:
                    st.markdown("**💪 Strong Areas**")
                    for area in result.strong_areas[:3]:
                        st.success(area)

                # Interview button for shortlisted
                if result.recommendation != RecommendationTier.WEAK_MATCH:
                    if st.button(f"🎤 Interview {result.candidate_name}", key=f"btn_{result.candidate_name}"):
                        st.session_state.current_interview_candidate = result.candidate_name
                        st.session_state.page = "interview"
                        st.rerun()

    # ── Comparison table ─────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📋 Comparison Table")

    df = pd.DataFrame([{
        "Candidate": r.candidate_name,
        "Score": f"{r.resume_match_score:.0%}",
        "Recommendation": r.recommendation.value,
        "Matching Skills": len(r.matching_skills),
        "Missing Skills": len(r.missing_skills),
        "Transferable": len(r.transferable_skills),
    } for r in results])

    st.dataframe(df, use_container_width=True, hide_index=True)


# ================================================================
# PAGE 4: INTERVIEW CONSOLE
# ================================================================

def page_interview():
    st.markdown('<div class="main-header">🎤 Interview Console</div>', unsafe_allow_html=True)

    if not st.session_state.shortlisted:
        st.info("No shortlisted candidates. Complete Stage 1 ranking first.")
        return

    workflow = get_workflow()

    # ── Candidate selector ───────────────────────────────────
    candidate_names = [r.candidate_name for r in st.session_state.shortlisted]
    selected = st.selectbox(
        "Select candidate to interview:",
        candidate_names,
        index=candidate_names.index(st.session_state.current_interview_candidate)
        if st.session_state.current_interview_candidate in candidate_names else 0
    )
    st.session_state.current_interview_candidate = selected

    # Get candidate data
    resume = next((r for r in st.session_state.resumes if r.candidate_name == selected), None)
    jd = st.session_state.jd
    match_result = next((r for r in st.session_state.match_results if r.candidate_name == selected), None)

    if not resume or not jd:
        st.error("Candidate data missing. Please re-upload resumes.")
        return

    # ── Interview status ──────────────────────────────────────
    interview_state = st.session_state.interview_states.get(selected)
    qa_history = st.session_state.interview_questions.get(selected, [])

    col1, col2 = st.columns([2, 1])

    with col2:
        st.markdown("### 📋 Candidate Info")
        if match_result:
            st.metric("Resume Score", f"{match_result.resume_match_score:.0%}")
        st.markdown(f"**Experience:** {resume.total_experience_years:.1f} years")
        st.markdown(f"**Top Skills:**")
        for skill in resume.skills[:6]:
            st.markdown(f"• {skill}")

        if interview_state:
            st.markdown("---")
            st.markdown("### 🎯 Interview State")
            st.metric("Questions Asked",
                      f"{interview_state.questions_asked}/10")
            st.metric("Confidence", f"{interview_state.confidence_score:.0%}")
            if interview_state.validated_skills:
                st.markdown("**✅ Validated:**")
                for s in interview_state.validated_skills:
                    st.success(s, icon="✅")
            if interview_state.pending_skills:
                st.markdown("**⏳ Pending:**")
                for s in interview_state.pending_skills:
                    st.info(s)

    with col1:
        # ── Start interview ──────────────────────────────────
        if not interview_state:
            st.markdown("### 🚀 Start Interview")
            st.info(f"Ready to interview **{selected}** for **{jd.title}**")

            if match_result:
                st.markdown("**Skills to assess:**")
                skills_preview = jd.required_skills[:5]
                st.write(" • ".join(skills_preview))

            if st.button("▶️ Start Interview", type="primary", use_container_width=True):
                with st.spinner("Initializing interview..."):
                    result = workflow.start_interview(
                        selected,
                        resume,
                        jd,
                        match_result.resume_match_score if match_result else 0.0,
                    )
                    if result.get("error_message"):
                        st.error(result["error_message"])
                        return
                    st.session_state.interview_states[selected] = result["interview_state"]
                    st.session_state.interview_questions[selected] = []
                    st.rerun()

        # ── Active interview ──────────────────────────────────
        elif not interview_state.interview_complete:
            st.markdown("### 💬 Interview in Progress")

            # Show Q&A history
            if qa_history:
                st.markdown("**Previous Questions & Answers:**")
                for i, (q, a) in enumerate(qa_history):
                    with st.expander(f"Q{i+1}: {q[:60]}...", expanded=False):
                        st.markdown(f'<div class="question-box">❓ {q}</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="info-box">💬 {a}</div>', unsafe_allow_html=True)

            st.markdown("---")

            # Generate next question if no current question
            if "current_question" not in st.session_state or \
               st.session_state.get("current_q_candidate") != selected:

                with st.spinner("Generating question..."):
                    result = workflow.generate_next_question(
                        interview_state, resume, jd
                    )
                    question = result.get("question")

                if question is None:
                    interview_state.interview_complete = True
                    st.session_state.interview_states[selected] = interview_state
                    st.rerun()
                else:
                    st.session_state.current_question = question
                    st.session_state.current_q_candidate = selected

            current_q = st.session_state.get("current_question")
            if current_q:
                # Display current question
                q_type_emoji = {
                    "conceptual": "🧠",
                    "practical": "🔧",
                    "debugging": "🐛",
                    "architecture": "🏗️",
                    "followup": "🔍",
                }.get(current_q.question_type.value, "❓")

                st.markdown(f'<div class="question-box">{q_type_emoji} <strong>Q{interview_state.questions_asked}:</strong> {current_q.question_text}</div>',
                            unsafe_allow_html=True)
                st.caption(f"Topic: {current_q.target_skill} | Difficulty: {'⭐' * current_q.difficulty}")

                # Answer input
                answer = st.text_area(
                    "Your Answer:",
                    height=150,
                    placeholder="Type your answer here...",
                    key=f"answer_{selected}_{interview_state.questions_asked}"
                )

                col_submit, col_skip = st.columns([3, 1])
                with col_submit:
                    if st.button("✅ Submit Answer", type="primary", use_container_width=True):
                        if not answer.strip():
                            st.warning("Please provide an answer before submitting.")
                        else:
                            with st.spinner("Evaluating answer..."):
                                result = workflow.submit_answer(
                                    selected, interview_state, current_q, answer
                                )
                                if result.get("error_message"):
                                    st.error(result["error_message"])
                                    return
                                updated_state = result["updated_state"]

                                # Save Q&A to history
                                qa_history.append((current_q.question_text, answer))
                                st.session_state.interview_questions[selected] = qa_history
                                st.session_state.interview_states[selected] = updated_state

                                # Clear current question (will generate next on rerun)
                                if "current_question" in st.session_state:
                                    del st.session_state.current_question
                                if "current_q_candidate" in st.session_state:
                                    del st.session_state.current_q_candidate

                            st.rerun()

                with col_skip:
                    if st.button("⏭️ Skip", use_container_width=True):
                        qa_history.append((current_q.question_text, "[Skipped]"))
                        st.session_state.interview_questions[selected] = qa_history
                        if "current_question" in st.session_state:
                            del st.session_state.current_question
                        st.rerun()

        # ── Interview complete ────────────────────────────────
        else:
            st.success("🎉 Interview Complete!")
            st.markdown("### 📝 Interview Summary")

            # Show full Q&A
            for i, (q, a) in enumerate(qa_history):
                with st.expander(f"Q{i+1}: {q[:70]}..."):
                    st.markdown(f'<div class="question-box">❓ {q}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="info-box">💬 {a}</div>', unsafe_allow_html=True)

            if st.button("📊 Generate Final Evaluation", type="primary", use_container_width=True):
                with st.spinner("Generating evaluation..."):
                    result = workflow.generate_final_evaluation(
                        selected,
                        interview_state,
                        match_result,
                        jd.title,
                    )
                    if result.get("error_message"):
                        st.error(result["error_message"])
                        return
                    evaluation = result.get("final_evaluation")
                    if evaluation:

                        # Add to final evaluations
                        existing_names = [e.candidate_name for e in st.session_state.final_evaluations]
                        if selected not in existing_names:
                            st.session_state.final_evaluations.append(evaluation)
                        else:
                            st.session_state.final_evaluations = [
                                evaluation if e.candidate_name == selected else e
                                for e in st.session_state.final_evaluations
                            ]

                st.success("Evaluation generated! Go to **Final Rankings** to see results.")
                if st.button("View Rankings →"):
                    st.session_state.page = "rankings"
                    st.rerun()


# ================================================================
# PAGE 5: FINAL RANKINGS + RECRUITER CHAT
# ================================================================

def page_rankings():
    st.markdown('<div class="main-header">🏆 Final Rankings & Recruiter Chat</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Stage 2: Post-Interview Rankings</div>', unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["🏆 Final Rankings", "💬 Recruiter Chat Assistant"])

    # ── TAB 1: Rankings ──────────────────────────────────────
    with tab1:
        if not st.session_state.final_evaluations:
            st.info("No evaluations yet. Complete interviews first.")
            return

        workflow = get_workflow()
        evaluations = workflow.rank_final(st.session_state.final_evaluations)

        st.markdown(f"### Results: {len(evaluations)} Candidate(s) Evaluated")

        # ── Leaderboard ──────────────────────────────────────
        from schemas import FinalRecommendation

        rec_emoji = {
            FinalRecommendation.STRONG_HIRE: "🥇",
            FinalRecommendation.HIRE: "🥈",
            FinalRecommendation.MAYBE: "🥉",
            FinalRecommendation.NO_HIRE: "❌",
        }

        for rank, ev in enumerate(evaluations, 1):
            emoji = rec_emoji.get(ev.final_recommendation, "❓")
            score_color = "score-high" if ev.overall_score >= 0.75 else ("score-mid" if ev.overall_score >= 0.55 else "score-low")

            with st.expander(
                f"{emoji} #{rank} {ev.candidate_name} — Overall: {ev.overall_score:.0%} | {ev.final_recommendation.value}",
                expanded=(rank <= 2)
            ):
                # Score breakdown
                score_cols = st.columns(5)
                metrics = [
                    ("Resume", ev.resume_score, "30%"),
                    ("Interview", ev.interview_score, "40%"),
                    ("Reasoning", ev.reasoning_score, "15%"),
                    ("Communication", ev.communication_score, "10%"),
                    ("Confidence", ev.confidence_score, "5%"),
                ]
                for col, (label, score, weight) in zip(score_cols, metrics):
                    col.metric(label, f"{score:.0%}", help=f"Weight: {weight}")

                # Overall score bar
                st.progress(ev.overall_score, text=f"Overall Score: {ev.overall_score:.0%}")

                # Strengths & Weaknesses
                s_col, w_col = st.columns(2)
                with s_col:
                    st.markdown("**💪 Strengths**")
                    for s in ev.strengths:
                        st.success(s)
                with w_col:
                    st.markdown("**⚠️ Areas to Improve**")
                    for w in ev.weaknesses:
                        st.warning(w)

                if ev.interview_summary:
                    st.markdown("**📝 Interview Summary**")
                    st.markdown(f"> {ev.interview_summary}")

        # ── Summary table ─────────────────────────────────────
        st.markdown("---")
        st.markdown("### 📋 Rankings Summary Table")

        df = pd.DataFrame([{
            "Rank": i,
            "Candidate": ev.candidate_name,
            "Overall": f"{ev.overall_score:.0%}",
            "Resume": f"{ev.resume_score:.0%}",
            "Interview": f"{ev.interview_score:.0%}",
            "Reasoning": f"{ev.reasoning_score:.0%}",
            "Communication": f"{ev.communication_score:.0%}",
            "Recommendation": ev.final_recommendation.value,
        } for i, ev in enumerate(evaluations, 1)])

        st.dataframe(df, use_container_width=True, hide_index=True)

        # ── Export ────────────────────────────────────────────
        if st.button("📥 Export Results as JSON"):
            export_data = [
                {
                    "candidate": ev.candidate_name,
                    "overall_score": ev.overall_score,
                    "recommendation": ev.final_recommendation.value,
                    "strengths": ev.strengths,
                    "weaknesses": ev.weaknesses,
                    "summary": ev.interview_summary,
                }
                for ev in evaluations
            ]
            st.download_button(
                "💾 Download JSON",
                data=json.dumps(export_data, indent=2),
                file_name="recruitment_results.json",
                mime="application/json"
            )

    # ── TAB 2: Recruiter Chat ─────────────────────────────────
    with tab2:
        st.markdown("### 💬 Ask the Recruiter Assistant")
        st.caption("Ask questions about candidates, scores, policies, or hiring decisions.")

        # Chat history display
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Chat input
        if prompt := st.chat_input("Ask about candidates or hiring policies..."):
            # Add user message
            st.session_state.chat_history.append({"role": "user", "content": prompt})

            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = _recruiter_chat(prompt)
                st.markdown(response)

            st.session_state.chat_history.append({"role": "assistant", "content": response})


def _recruiter_chat(query: str) -> str:
    """Handle recruiter chat queries"""
    candidate_summary = ""
    if st.session_state.final_evaluations:
        for ev in st.session_state.final_evaluations:
            candidate_summary += (
                f"\n{ev.candidate_name}: Overall={ev.overall_score:.2f}, "
                f"Resume={ev.resume_score:.2f}, Interview={ev.interview_score:.2f}, "
                f"Recommendation={ev.final_recommendation.value}"
                f"\nStrengths: {', '.join(ev.strengths[:2])}"
                f"\nWeaknesses: {', '.join(ev.weaknesses[:2])}\n"
            )
    elif st.session_state.match_results:
        for r in st.session_state.match_results[:5]:
            candidate_summary += (
                f"\n{r.candidate_name}: ResumeScore={r.resume_match_score:.2f}, "
                f"Tier={r.recommendation.value}\n"
            )

    if not candidate_summary:
        candidate_summary = "No candidate data available yet."

    result = get_workflow().recruiter_chat(query, candidate_summary)
    return result.get("response", "I could not generate a response.")


# ================================================================
# MAIN ROUTER
# ================================================================

render_sidebar()

page_map = {
    "home":      page_home,
    "upload":    page_upload,
    "dashboard": page_dashboard,
    "interview": page_interview,
    "rankings":  page_rankings,
}

current_page = st.session_state.get("page", "home")
page_fn = page_map.get(current_page, page_home)
page_fn()
