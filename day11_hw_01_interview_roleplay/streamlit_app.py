"""체크포인터가 저장하는 LangGraph 면접 세션의 Streamlit 대화 화면."""

import os
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values

from session_store import (
    compile_checkpointed_graph,
    connect_session_database,
    create_session,
    list_sessions,
    resume_session,
)


HERE = Path(__file__).resolve().parent


def load_env() -> None:
    """저장소 맨 위의 .env에서 필요한 키를 환경 변수로 읽습니다."""
    folders = [HERE, *HERE.parents]
    roots = [folder for folder in folders
             if (folder / ".env").is_file() and (folder / "pyproject.toml").is_file()]
    nearest = [folder for folder in folders if (folder / ".env").is_file()]
    for folder in (roots or nearest)[:1]:
        for key, value in dotenv_values(folder / ".env").items():
            if value:
                os.environ[key] = value


@st.cache_resource
def load_interview_backend():
    """앱이 실행되는 동안 SQLite 연결과 체크포인터 그래프를 재사용합니다."""
    connection = connect_session_database()
    graph = compile_checkpointed_graph(connection)
    return connection, graph


def message_role(message) -> str | None:
    """LangChain 메시지 종류를 Streamlit 말풍선 역할로 바꿉니다."""
    kind = getattr(message, "type", None)
    if isinstance(message, dict):
        kind = message.get("type") or message.get("role")
    if kind in {"human", "user"}:
        return "user"
    if kind in {"ai", "assistant"}:
        return "assistant"
    return None


def message_content(message) -> str:
    """저장된 LangChain 메시지의 내용을 화면에 표시할 문자열로 돌려줍니다."""
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content", "")
    return str(content)


def update_graph_status(status, update: dict, elapsed: float) -> None:
    """완료된 그래프 노드와 처리 시간을 대기 상태에 표시합니다."""
    seconds = f"{elapsed:.1f}초"
    for node, result in update.items():
        if node == "classify_input":
            label = f"발화 분류 완료: {result.get('input_type', '확인')} ({seconds})"
        elif node == "select_interviewer":
            label = f"{result.get('interviewer', '면접관')} 면접관 선택 완료 ({seconds})"
        elif node == "check_answer":
            scores = result.get("scores", [])
            count = len(scores)
            score = scores[-1] if scores else "-"
            if count >= 5:
                next_step = "결과 리포트 작성 중"
            else:
                next_step = "다음 질문 작성 중"
            label = f"{count}라운드 채점 완료: {score}/5 ({seconds}) · {next_step}"
        elif node == "make_question":
            label = f"질문 생성 완료 ({seconds})"
        elif node == "respond_result":
            label = f"결과 리포트 작성 완료 ({seconds})"
        elif node == "speak_chat":
            label = f"응답 완료 ({seconds})"
        else:
            label = f"{node} 단계 완료 ({seconds})"
        status.update(label=label, state="running", expanded=True)


load_env()
st.set_page_config(page_title="면접 롤플레잉", page_icon=":material/record_voice_over:")
st.title("면접 롤플레잉")
st.caption("회사와 직무별 면접 세션을 저장하고, 목록에서 골라 이어 할 수 있습니다.")

missing = [name for name in ("UPSTAGE_API_KEY", "TIMELY_API_KEY") if not os.getenv(name)]
if missing:
    st.warning(f"저장소 맨 위 .env에 다음 키를 설정하세요: {', '.join(missing)}")
    st.stop()

connection, graph = load_interview_backend()

for key, initial_value in (
    ("active_thread_id", None),
    ("pending_new_session", False),
    ("pending_company", ""),
    ("pending_job_role", ""),
):
    if key not in st.session_state:
        st.session_state[key] = initial_value

with st.sidebar:
    st.header("새 면접 세션")
    with st.form("new_interview_session"):
        company_input = st.text_input("지원 회사")
        job_role_input = st.text_input("지원 직무")
        create_clicked = st.form_submit_button("새 세션")

    if create_clicked:
        if not company_input.strip() or not job_role_input.strip():
            st.error("회사와 직무를 모두 입력하세요.")
        else:
            st.session_state.pending_company = company_input.strip()
            st.session_state.pending_job_role = job_role_input.strip()
            st.session_state.pending_new_session = True
            st.session_state.active_thread_id = None
            st.session_state.pop("session_picker", None)

    if st.session_state.pending_new_session:
        st.info(
            f"{st.session_state.pending_company} · {st.session_state.pending_job_role} 세션을 준비했습니다. "
            "본문에서 기술·인성·압박 면접관을 골라 시작하세요."
        )
        if st.button("새 세션 취소"):
            st.session_state.pending_new_session = False
            st.session_state.pending_company = ""
            st.session_state.pending_job_role = ""
            st.rerun()

# 라디오에서 선택한 thread_id는 다음 Streamlit 재실행에서 활성 세션이 됩니다.
if not st.session_state.pending_new_session:
    picker_id = st.session_state.get("session_picker")
    if picker_id:
        st.session_state.active_thread_id = picker_id

# chat_input은 페이지 하단에 고정됩니다. 입력을 먼저 처리해 새 세션도
# 이번 화면 재실행의 세션 목록과 선택 항목에 바로 반영합니다.
prompt = st.chat_input("예: 기술 면접 시작해 줘 또는 현재 질문에 답해 주세요")
if prompt:
    if st.session_state.pending_new_session:
        with st.status("발화를 분류하고 있습니다...", expanded=True) as status:
            thread_id, _ = create_session(
                connection,
                graph,
                st.session_state.pending_company,
                st.session_state.pending_job_role,
                prompt,
                progress_callback=lambda update, elapsed: update_graph_status(
                    status, update, elapsed
                ),
            )
            status.update(label="새 면접 세션을 시작했습니다.", state="complete", expanded=False)
        st.session_state.active_thread_id = thread_id
        st.session_state.pending_new_session = False
        st.session_state.pending_company = ""
        st.session_state.pending_job_role = ""
        # 새 ID를 라디오가 만들어지기 전에 선택하도록 이전 위젯 값을 초기화합니다.
        st.session_state.pop("session_picker", None)
    elif st.session_state.active_thread_id:
        with st.status("발화를 분류하고 있습니다...", expanded=True) as status:
            resume_session(
                connection,
                graph,
                st.session_state.active_thread_id,
                prompt,
                progress_callback=lambda update, elapsed: update_graph_status(
                    status, update, elapsed
                ),
            )
            status.update(label="응답을 준비했습니다.", state="complete", expanded=False)
    else:
        st.warning("사이드바에서 세션을 고르거나 새 세션을 먼저 만드세요.")

sessions = list_sessions(connection, graph)
session_by_id = {session["thread_id"]: session for session in sessions}

with st.sidebar:
    st.divider()
    st.header("저장된 세션")
    if st.session_state.pending_new_session:
        st.caption("새 세션을 시작하면 기존 목록에서 세션을 고를 수 있습니다.")
    elif sessions:
        session_ids = [session["thread_id"] for session in sessions]

        def session_label(thread_id: str) -> str:
            session = session_by_id[thread_id]
            interviewer = session["interviewer"] or "면접관 선택 전"
            updated = datetime.fromisoformat(session["updated_at"]).astimezone().strftime("%Y-%m-%d %H:%M")
            return (
                f"{session['company']} · {session['job_role']} | {interviewer} | "
                f"답변 {session['completed_rounds']}/5 | 최근 {updated}"
            )

        active_id = st.session_state.active_thread_id
        default_index = session_ids.index(active_id) if active_id in session_ids else 0
        selected_id = st.radio(
            "이어 할 세션",
            session_ids,
            index=default_index,
            format_func=session_label,
            key="session_picker",
        )
        st.session_state.active_thread_id = selected_id
    else:
        st.caption("아직 저장된 세션이 없습니다.")

if st.session_state.pending_new_session:
    st.subheader(
        f"{st.session_state.pending_company} · {st.session_state.pending_job_role}"
    )
    st.info("면접관을 선택해 시작하세요: 기술 면접, 인성 면접, 압박 면접 중 하나를 입력합니다.")
elif st.session_state.active_thread_id in session_by_id:
    active_id = st.session_state.active_thread_id
    config = {"configurable": {"thread_id": active_id}}
    state = graph.get_state(config).values
    session = session_by_id[active_id]

    interviewer = state.get("interviewer") or "선택 전"
    st.subheader(f"{session['company']} · {session['job_role']} · {interviewer} 면접")
    completed = len(state.get("scores", []))
    scores = state.get("scores", [])
    score_text = ", ".join(str(score) for score in scores) if scores else "아직 없음"
    st.write(f"완료 답변 {completed}/5 · 라운드별 점수 {score_text} · 누적 점수 {sum(scores)}")

    for message in state.get("messages", []):
        role = message_role(message)
        if role:
            with st.chat_message(role):
                st.markdown(message_content(message).replace("\n", "  \n"))
else:
    st.info("저장된 세션을 고르거나 사이드바에서 새 세션을 시작하세요.")
