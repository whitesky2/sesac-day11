"""회사·직무가 다른 두 세션을 저장하고 하나만 이어 하는 확인 스크립트."""

import sqlite3

from session_store import (
    DATABASE_PATH,
    compile_checkpointed_graph,
    connect_session_database,
    create_session,
    list_sessions,
    resume_session,
)


def sample_answer(job_role: str, round_number: int) -> str:
    """실제 경력이 아닌 실행 확인용 가상 답변을 만듭니다."""
    if "백엔드" in job_role:
        answers = {
            1: (
                "가상의 주문 서비스에서 장애가 난 상황이라면 먼저 영향받는 API와 시작 시각을 확인하고, "
                "최근 배포와 트래픽 변화를 대조하겠습니다. p95 지연과 오류율을 본 뒤 분산 추적으로 "
                "애플리케이션, DB, 캐시 중 병목을 좁히고, 우회나 롤백으로 영향을 줄인 다음 같은 부하에서 검증하겠습니다."
            ),
            2: (
                "의존 서비스가 느려지면 먼저 호출별 타임아웃을 예산에 맞춰 설정하겠습니다. "
                "멱등성이 보장되는 요청만 제한적으로 지수 백오프와 지터를 두고 재시도하며, "
                "오류율이 임계치를 넘으면 서킷 브레이커로 추가 부하를 막겠습니다. 이후 p95 지연과 오류율로 회복을 확인하겠습니다."
            ),
            3: (
                "처리량을 높이는 변경은 먼저 병목 지표로 우선순위를 정하겠습니다. "
                "캐시는 데이터 변경 빈도와 허용 가능한 오래된 값의 범위를 보고 적용하고, "
                "비동기화는 즉시 응답이 필요 없는 작업에 한정하겠습니다. 작은 비율로 배포해 지연·오류율과 데이터 정합성을 검증하겠습니다."
            ),
        }
    else:
        answers = {
            1: (
                "가상의 프로젝트에서 팀마다 성공 기준이 달랐다고 가정하면, 먼저 각 팀이 해결하려는 문제와 "
                "사용자를 확인하겠습니다. 공통 목표를 하나의 지표로 합의하고, 정의와 집계 기준을 문서화한 뒤 "
                "대시보드로 함께 추적하겠습니다. 의견이 남으면 소규모 실험으로 비교하겠습니다."
            ),
            2: (
                "분석 결과를 공유하기 전에는 원천 데이터의 누락·중복과 기간별 분포를 점검하겠습니다. "
                "지표 정의를 현업 담당자와 확인하고, 기준 기간과 비교 대상을 맞춘 뒤 결론과 한계를 함께 전달하겠습니다. "
                "재현 가능한 쿼리와 검증 결과도 남기겠습니다."
            ),
            3: (
                "새로운 요청이 기존 분석과 충돌하면 먼저 의사결정 시점과 영향 범위를 확인하겠습니다. "
                "긴급도와 기대 효과를 근거로 우선순위를 협의하고, 범위를 나눠 빠르게 확인할 부분과 후속 분석을 구분하겠습니다. "
                "결과를 공유한 뒤 실제 의사결정에 도움이 됐는지 되짚겠습니다."
            ),
        }
    return answers[round_number]


def print_sessions(title: str, sessions: list[dict]) -> None:
    print(f"\n{title}")
    for session in sessions:
        print(
            f"thread_id={session['thread_id']} | {session['company']} · {session['job_role']} · "
            f"{session['interviewer']} 면접 | 진행={session['completed_rounds']}/5 | "
            f"점수={session['scores']} | 총점={session['total_score']}"
        )


def main() -> None:
    connection = connect_session_database()
    try:
        graph = compile_checkpointed_graph(connection)
        first_id, first_state = create_session(
            connection, graph, "네이버", "백엔드 개발자", "기술 면접 시작해 줘"
        )
        second_id, second_state = create_session(
            connection, graph, "카카오", "데이터 분석가", "인성 면접 시작해 줘"
        )
        print("실행 예시 답변은 실제 사용자의 경력을 나타내지 않습니다.")
        print(
            f"새 세션: {first_state['company']} · {first_state['job_role']} · "
            f"{first_state['interviewer']} (thread_id={first_id})"
        )
        print(
            f"새 세션: {second_state['company']} · {second_state['job_role']} · "
            f"{second_state['interviewer']} (thread_id={second_id})"
        )

        for thread_id, job_role in (
            (first_id, "백엔드 개발자"),
            (second_id, "데이터 분석가"),
        ):
            for round_number in (1, 2):
                state = resume_session(
                    connection, graph, thread_id, sample_answer(job_role, round_number)
                )
                if len(state["scores"]) != round_number:
                    raise AssertionError(f"{thread_id}의 {round_number}라운드 채점이 저장되지 않았습니다.")

        connection.close()

        # 새 SQLite 연결과 새 Saver·그래프를 만들어 저장 상태를 복구합니다.
        connection = connect_session_database(DATABASE_PATH)
        graph = compile_checkpointed_graph(connection)
        before_resume = list_sessions(connection, graph)
        print_sessions("새 연결로 복구한 두 세션", before_resume)

        by_id = {session["thread_id"]: session for session in before_resume}
        if len(by_id[first_id]["scores"]) != 2:
            raise AssertionError("첫 세션은 재개 전 점수가 두 개여야 합니다.")
        if len(by_id[second_id]["scores"]) != 2:
            raise AssertionError("둘째 세션은 재개 전 점수가 두 개여야 합니다.")

        resumed_state = resume_session(
            connection, graph, first_id, sample_answer("백엔드 개발자", 3)
        )
        after_resume = list_sessions(connection, graph)
        after_by_id = {session["thread_id"]: session for session in after_resume}
        if len(resumed_state["scores"]) != 3:
            raise AssertionError("선택한 세션이 세 번째 답변까지 이어지지 않았습니다.")
        if after_by_id[second_id]["scores"] != by_id[second_id]["scores"]:
            raise AssertionError("선택하지 않은 세션의 점수가 바뀌었습니다.")
        print_sessions("첫 세션만 이어 한 뒤", after_resume)

        tables = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
        ]
        print(f"\nDB: {DATABASE_PATH}")
        print(f"테이블: {tables}")
        print("확인 완료: 첫 세션 점수 3개, 둘째 세션 점수는 재개 전과 동일합니다.")
    finally:
        if connection:
            connection.close()


if __name__ == "__main__":
    main()
