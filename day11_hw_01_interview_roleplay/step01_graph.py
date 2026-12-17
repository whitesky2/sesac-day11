"""1단계 면접 롤플레잉 그래프: 입력 분류, 면접관 선택, 유형별 라우팅."""

import os
from pathlib import Path
from typing import Annotated, Literal, TypedDict

import httpx2
from dotenv import dotenv_values
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langchain_typesafe import Choice, TypeSafeClassifier


HERE = Path(__file__).resolve().parent
INPUT_TYPES = Literal["면접", "채점", "결과", "질문", "잡담"]
INTERVIEWERS = Literal["기술", "인성", "압박"]
UTTERANCE = "utterance_type"
INTERVIEWER = "interviewer"


class InterviewState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    company: str
    job_role: str
    interviewer: INTERVIEWERS | None
    current_question: str | None
    input_type: INPUT_TYPES | None
    input_probabilities: dict[str, float]
    interviewer_probabilities: dict[str, float]


INPUT_QUESTION = Choice(
    instructions=(
        "사용자의 이번 발화를 선택지 정의에 따라 하나로 분류하세요. 현재 면접 질문은 "
        "발화를 이해하기 위한 맥락입니다. 현재 질문에 대한 답변이라면 ‘잘 모르겠습니다’, "
        "‘경험이 없습니다’처럼 짧은 답도 채점으로 분류하세요. 면접관 선택, 결과 조회, "
        "질문 요청을 명시한 말은 해당 유형으로 분류하세요."
    ),
    criteria={
        "면접": "기술·인성·압박 가운데 면접관을 선택해 면접을 시작하려는 요청",
        "채점": (
            "현재 면접 질문에 대한 사용자의 답변. ‘잘 모르겠습니다’, ‘경험이 없습니다’처럼 "
            "짧거나 답변이 부족한 말도 답변으로 포함한다."
        ),
        "결과": "현재까지의 면접 내용에 대하여 결과 조회를 요청하는 말",
        "질문": "면접관에게 면접 연습 질문을 내 달라고 요청하는 말",
        "잡담": "위 네 가지 유형에 해당하지 않는 말",
    },
)

INTERVIEWER_QUESTION = Choice(
    instructions="사용자가 선택하려는 면접관은 누구인가요? 요청한 면접 종류를 기준으로 하나를 고르세요.",
    criteria={
        "기술": "직무 지식, 기술 역량, 문제 해결 과정을 묻는 기술 면접관",
        "인성": "협업, 태도, 가치관, 경험을 묻는 인성 면접관",
        "압박": "날카로운 반박이나 압박 질문을 하는 압박 면접관",
    },
)


def load_jev() -> TypeSafeClassifier:
    """저장소 루트의 키를 읽고 Jev 분류기를 준비합니다."""
    roots = [folder for folder in [HERE, *HERE.parents]
             if (folder / ".env").is_file() and (folder / "pyproject.toml").is_file()]
    env = dotenv_values(roots[0] / ".env") if roots else {}
    api_key = env.get("TIMELY_API_KEY") or os.getenv("TIMELY_API_KEY")
    if not api_key:
        raise RuntimeError("저장소 루트 .env에 TIMELY_API_KEY를 설정하세요.")
    client = httpx2.Client(timeout=30)
    return TypeSafeClassifier(
        model="jev", api_key=api_key,
        base_url="https://api.timelyrouter.ai", client=client,
    )


def latest_user_message(state: InterviewState) -> str:
    """대화 기록에서 가장 최근 사용자 발화를 찾습니다."""
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            return str(message.content)
        if isinstance(message, dict) and message.get("role") == "user":
            return str(message.get("content", ""))
    return ""


def state_for_classifier(state: InterviewState) -> dict:
    """Jev가 발화 의도를 판단하도록 현재 질문과 세션 맥락을 제공합니다."""
    return {
        "user_message": latest_user_message(state),
        "current_question": state.get("current_question"),
        "company": state.get("company", ""),
        "job_role": state.get("job_role", ""),
        "interviewer": state.get("interviewer"),
    }


def classify_input(state: InterviewState) -> dict:
    """Jev Choice로 발화 유형과 각 선택지 확률을 기록합니다."""
    answer = load_jev().invoke({
        "state": state_for_classifier(state),
        "questions": {UTTERANCE: INPUT_QUESTION},
    }).choices[UTTERANCE]
    update = {
        "input_type": answer.choice,
        "input_probabilities": answer.probabilities,
    }
    interviewer = state.get("interviewer")
    question = state.get("current_question")
    guidance = None
    if answer.choice == "면접" and interviewer is not None:
        guidance = f"이 세션의 면접관은 {interviewer}으로 정해져 있습니다. 다른 면접관은 새 세션에서 선택해 주세요."
    elif answer.choice == "채점" and (interviewer is None or not question):
        guidance = "먼저 면접관을 선택하고 질문을 받은 뒤 답변해 주세요."
    elif answer.choice == "질문" and interviewer is None:
        guidance = "먼저 기술, 인성, 압박 가운데 면접관을 선택해 주세요."
    elif answer.choice == "질문" and question:
        guidance = f"현재 질문은 ‘{question}’입니다. 이 질문에 답해 주세요."
    if guidance:
        update["messages"] = [AIMessage(content=guidance)]
    return update


def select_interviewer(state: InterviewState) -> dict:
    """면접 유형일 때만 Jev Choice로 기술·인성·압박 면접관을 선택합니다."""
    answer = load_jev().invoke({
        "state": state_for_classifier(state),
        "questions": {INTERVIEWER: INTERVIEWER_QUESTION},
    }).choices[INTERVIEWER]
    return {
        "interviewer": answer.choice,
        "interviewer_probabilities": answer.probabilities,
        "messages": [AIMessage(content=f"{answer.choice} 면접관을 선택했습니다.")],
    }


def route_by_input(state: InterviewState) -> str:
    """분류 결과와 현재 상태로 다음 노드 하나 또는 END를 선택합니다."""
    input_type = state.get("input_type")
    interviewer = state.get("interviewer")
    question = state.get("current_question")
    if input_type == "면접":
        return "select_interviewer" if interviewer is None else END
    if input_type == "채점":
        return "check_answer" if interviewer is not None and question else END
    if input_type == "결과":
        return "respond_result"
    if input_type == "질문":
        if interviewer is None:
            return END
        return "make_question" if question is None else END
    if input_type == "잡담":
        return "speak_chat"
    return END


def placeholder(node_name: str):
    """아직 구현하지 않은 기능의 도착 여부를 보여 주는 자리 표시 노드를 만듭니다."""
    def node(_state: InterviewState) -> dict:
        return {"messages": [AIMessage(content=f"{node_name} 자리 표시 노드에 도착했습니다.")]}
    return node


def build_graph():
    builder = StateGraph(InterviewState)
    builder.add_node("classify_input", classify_input)
    builder.add_node("select_interviewer", select_interviewer)
    builder.add_node("check_answer", placeholder("check_answer"))
    builder.add_node("respond_result", placeholder("respond_result"))
    builder.add_node("make_question", placeholder("make_question"))
    # README 상세 엣지는 잡담을 END로 보냅니다. speak_chat은 이름만 등록된 미연결 노드입니다.
    builder.add_node("speak_chat", placeholder("speak_chat"))
    builder.add_edge(START, "classify_input")
    builder.add_conditional_edges(
        "classify_input",
        route_by_input,
        {
            "select_interviewer": "select_interviewer",
            "check_answer": "check_answer",
            "respond_result": "respond_result",
            "make_question": "make_question",
            "speak_chat": "speak_chat",
            END: END,
        },
    )
    builder.add_edge("select_interviewer", "make_question")
    for node_name in ("check_answer", "respond_result", "make_question", "speak_chat"):
        builder.add_edge(node_name, END)
    return builder.compile()


graph = build_graph()
