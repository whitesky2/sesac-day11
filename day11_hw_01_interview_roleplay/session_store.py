"""면접 그래프 체크포인터와 앱 세션 목록을 관리합니다."""

import sqlite3
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from step01_graph import HERE, InterviewState, build_graph


DATABASE_PATH = HERE / "checkpoint.db"
ProgressCallback = Callable[[dict, float], None]


def connect_session_database(database_path: Path = DATABASE_PATH) -> sqlite3.Connection:
    """체크포인트와 세션 목록을 담을 SQLite 연결을 엽니다."""
    connection = sqlite3.connect(database_path, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    connection.execute(
        """CREATE TABLE IF NOT EXISTS interview_sessions (
            thread_id TEXT PRIMARY KEY,
            company TEXT NOT NULL,
            job_role TEXT NOT NULL,
            interviewer TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )"""
    )
    connection.commit()
    return connection


def compile_checkpointed_graph(connection: sqlite3.Connection):
    """열려 있는 SQLite 연결에 Saver를 붙여 단계 그래프를 컴파일합니다."""
    checkpointer = SqliteSaver(connection)
    checkpointer.setup()
    return build_graph(checkpointer=checkpointer)


def _config(thread_id: str) -> dict[str, dict[str, str]]:
    return {"configurable": {"thread_id": thread_id}}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stream_graph(
    graph: Any,
    inputs: dict,
    config: dict,
    progress_callback: ProgressCallback | None,
) -> None:
    """노드가 끝날 때 진행 정보와 해당 노드의 처리 시간을 전달합니다."""
    step_started = perf_counter()
    for update in graph.stream(inputs, config, stream_mode="updates"):
        elapsed = perf_counter() - step_started
        if progress_callback:
            progress_callback(update, elapsed)
        step_started = perf_counter()


def create_session(
    connection: sqlite3.Connection,
    graph: Any,
    company: str,
    job_role: str,
    interviewer_request: str,
    progress_callback: ProgressCallback | None = None,
) -> tuple[str, dict]:
    """새 UUID 세션의 첫 그래프 턴을 실행하고 목록 메타데이터를 저장합니다."""
    thread_id = str(uuid.uuid4())
    config = _config(thread_id)
    initial_state: InterviewState = {
        "messages": [HumanMessage(content=interviewer_request)],
        "company": company,
        "job_role": job_role,
        "interviewer": None,
        "current_question": None,
        "input_type": None,
        "input_probabilities": {},
        "interviewer_probabilities": {},
        "round_number": 1,
        "asked_questions": [],
        "scores": [],
        "feedback_history": [],
    }

    _stream_graph(graph, initial_state, config, progress_callback)
    state = graph.get_state(config).values
    created_at = _now()
    connection.execute(
        """INSERT INTO interview_sessions
           (thread_id, company, job_role, interviewer, created_at, updated_at)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (thread_id, company, job_role, state.get("interviewer"), created_at, created_at),
    )
    connection.commit()
    return thread_id, state


def list_sessions(connection: sqlite3.Connection, graph: Any) -> list[dict]:
    """세션 목록 메타데이터와 체크포인터에서 읽은 진행 상태를 함께 반환합니다."""
    rows = connection.execute(
        """SELECT thread_id, company, job_role, interviewer, created_at, updated_at
           FROM interview_sessions
           ORDER BY updated_at DESC, created_at DESC"""
    ).fetchall()
    sessions = []
    for row in rows:
        metadata = dict(row)
        state = graph.get_state(_config(metadata["thread_id"])).values
        scores = list(state.get("scores", []))
        sessions.append({
            **metadata,
            "round_number": state.get("round_number", 1),
            "completed_rounds": len(scores),
            "scores": scores,
            "total_score": sum(scores),
        })
    return sessions


def resume_session(
    connection: sqlite3.Connection,
    graph: Any,
    thread_id: str,
    user_message: str,
    progress_callback: ProgressCallback | None = None,
) -> dict:
    """같은 thread_id로 사용자 메시지 하나를 이어 실행합니다."""
    config = _config(thread_id)
    _stream_graph(
        graph,
        {"messages": [HumanMessage(content=user_message)]},
        config,
        progress_callback,
    )
    state = graph.get_state(config).values
    connection.execute(
        "UPDATE interview_sessions SET updated_at = ?, interviewer = ? WHERE thread_id = ?",
        (_now(), state.get("interviewer"), thread_id),
    )
    connection.commit()
    return state
