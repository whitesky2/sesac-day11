"""노트북이 가져와 씁니다. 이 파일은 고치지 않습니다.

11일차 유튜브 영상 분석 그래프입니다. 노트북 01 응용 2 에서 셀로 만든 것과 같은 본문이고, 노트북 02 응용 1 이 가져와 씁니다.
순서를 정해 둔 그래프입니다: 검색 노드 -> (영상이 없으면 검색어를 줄여 다시 검색) -> 상세 조회 노드 -> 분석 노드(구조화 출력).
"""

from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from utils.router_graph import llm
from utils.youtube_tools import get_video_details, search_videos

MAX_TRIES = 2  # 검색은 2번까지(하루 할당량을 아낍니다)
ANALYZE_PROMPT = """[역할]
너는 취업 준비생에게 공부할 유튜브 영상을 골라 주는 학습 도우미다.

[규칙]
- 사람이 보낸 영상 정보의 제목, 설명, 숫자로만 답한다.
- 영상 정보에 없는 내용은 지어내지 않는다. 영상 속 말(자막)은 보지 못했다.
- 조회수, 좋아요, 길이는 영상 정보의 숫자를 그대로 옮긴다.
- 설명의 해시태그, 링크, 광고, 멤버십 안내는 핵심 내용에 넣지 않는다.

[출력 형식]
- 핵심 내용은 영상마다 설명에서 뽑아 3개 이하로, 한 줄씩 짧게 쓴다.
- 추천 영상은 검색어와 맞는 내용인지와 반응(조회수, 좋아요)을 함께 보고 하나 고른다.
- 추천 대상과 추천 까닭은 한두 문장으로 쓴다."""


class VideoInsight(BaseModel):
    """영상 한 개의 분석 결과입니다."""

    title: str = Field(description="영상 제목")
    channel: str = Field(description="채널 이름")
    views: int = Field(description="조회수(영상 정보의 숫자 그대로)")
    likes: int = Field(description="좋아요 수(영상 정보의 숫자 그대로). 숨긴 영상은 0")
    minutes: float = Field(description="길이(분)")
    key_points: list[str] = Field(description="제목과 설명에서 뽑은 핵심 내용, 3개 이하")
    recommend_for: str = Field(description="이 영상이 맞는 사람 한 문장")


class VideoReport(BaseModel):
    """여러 영상을 견준 분석 보고서입니다."""

    videos: list[VideoInsight] = Field(description="영상마다 하나씩")
    best_video_title: str = Field(description="가장 추천하는 영상의 제목")
    reason: str = Field(description="그 영상을 추천하는 까닭 한두 문장")


# [State] 대화 메시지, 검색어, 검색 결과, 상세 정보, 분석 보고서, 검색 횟수
class VideoState(TypedDict):
    """유튜브 영상 분석 그래프의 State 입니다."""

    messages: Annotated[list, add_messages]  # 노드가 돌려준 메시지를 앞 메시지 뒤에 붙입니다(쌓임)
    query: str
    found: str
    details: str
    report: dict | None
    tries: int


def search_node(state):
    """검색어로 영상을 찾아 found 키에 넣고 검색 횟수를 셉니다."""
    found = search_videos.invoke({"query": state["query"], "count": 3})
    return {"found": found, "tries": state.get("tries", 0) + 1}


def route_after_search(state):
    """찾은 영상이 있으면 상세 조회로, 없으면 검색어를 줄여 다시 검색하고, 검색을 다 썼으면 끝냅니다."""
    if " | " in state["found"]:  # 찾은 영상 줄은 "영상 id | 제목 | 채널 | 올린 날" 꼴입니다
        return "detail"
    if state["tries"] < MAX_TRIES:
        return "shorten"
    return END


def shorten_query(state):
    """검색어의 마지막 낱말을 빼 더 짧은 검색어로 바꿉니다."""
    words = state["query"].split()
    return {"query": " ".join(words[:-1]) if len(words) > 1 else state["query"]}


def detail_node(state):
    """찾은 영상들의 id 를 쉼표로 이어 상세 정보를 받아 details 키에 넣습니다."""
    video_ids = ",".join(line.split(" | ")[0] for line in state["found"].splitlines())
    return {"details": get_video_details.invoke({"video_ids": video_ids})}


def analyze_node(state):
    """상세 정보를 VideoReport 로 분석해 report 키에 넣고, 추천 한 줄을 답으로 남깁니다."""
    report_llm = llm.with_structured_output(VideoReport)  # 구조화 출력은 도구가 없는 마지막 노드에서 씁니다
    report = report_llm.invoke([SystemMessage(ANALYZE_PROMPT), HumanMessage(f"검색어: {state['query']}\n\n영상 정보:\n{state['details']}")])
    answer = f"추천 영상: {report.best_video_title}\n까닭: {report.reason}"
    return {"report": report.model_dump(), "messages": [AIMessage(answer)]}


def add_video_nodes(builder):
    """검색, 검색어 줄이기, 상세 조회, 분석 노드와 그 사이 엣지를 builder 에 더합니다. 시작 엣지와 끝 엣지는 부르는 쪽이 잇습니다."""
    builder.add_node("search", search_node)
    builder.add_node("shorten", shorten_query)
    builder.add_node("detail", detail_node)
    builder.add_node("analyze", analyze_node)
    builder.add_conditional_edges("search", route_after_search, {"detail": "detail", "shorten": "shorten", END: END})
    builder.add_edge("shorten", "search")
    builder.add_edge("detail", "analyze")


def build_video_graph(checkpointer=None):
    """검색부터 분석까지 순서를 정해 둔 그래프를 만들어 컴파일합니다."""
    builder = StateGraph(VideoState)
    add_video_nodes(builder)
    builder.add_edge(START, "search")
    builder.add_edge("analyze", END)
    return builder.compile(checkpointer=checkpointer)
