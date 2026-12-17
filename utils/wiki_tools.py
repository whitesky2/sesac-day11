"""10일차 제공 도구: 한국어 위키백과 검색(API 키 없이 쓰는 공개 API).

노트북 01 기초 5 에서 직접 만들어 본 search_wikipedia 와 같은 도구입니다. 노트북 02 가 가져와 씁니다.
- 한국어 위키백과 API(https://ko.wikipedia.org/w/api.php)로 검색하고, 찾은 문서의 첫 부분 두 문장을 함께 받습니다. API 키는 필요 없습니다.
- 위키미디어 이용 정책에 따라 요청마다 User-Agent 에 이 프로그램의 이름과 연락처(WIKI_CONTACT, 내 GitHub 주소)를 적습니다. 노트북에서 wiki_tools.WIKI_CONTACT = "https://github.com/사용자이름" 처럼 정합니다. 위키미디어 요청 한도 문서(2026-12-15 확인)는 연락처가 있으면 분당 200번, 없으면 IP 하나당 분당 10번까지 받았습니다(강의실은 모두 같은 IP).
- 찾은 문서가 없거나 연결이 안 되면 예외 대신 안내 문장을 돌려줍니다(모델이 읽고 다음 행동을 정함).
"""

import requests
from langchain_core.tools import tool
from pydantic import BaseModel, Field


API_URL = "https://ko.wikipedia.org/w/api.php"  # 한국어 위키백과 API 주소
APP_NAME = "sesac-day10-practice/1.0"  # 누가 부르는지 알리는 프로그램 이름(위키미디어 이용 정책)
WIKI_CONTACT = ""  # 연락처(내 GitHub 주소). 노트북에서 정합니다


def make_headers():
    """User-Agent 에 프로그램 이름과 WIKI_CONTACT(내 GitHub 주소)를 넣은 요청 머리글을 돌려줍니다."""
    contact = WIKI_CONTACT.strip()  # 예: https://github.com/사용자이름
    return {"User-Agent": f"{APP_NAME} ({contact})" if contact else APP_NAME}


class WikiInput(BaseModel):
    """search_wikipedia 의 인자 스키마입니다."""
    query: str = Field(description="위키백과에서 찾을 낱말이나 짧은 구(예: 트랜스포머 기계 학습)")
    count: int = Field(default=3,  # 주지 않으면 3개
                       ge=1,  # 1 이상
                       le=5,  # 5 이하
                       description="돌려받을 문서 수")


@tool(args_schema=WikiInput)
def search_wikipedia(query: str, count: int = 3) -> str:
    """한국어 위키백과에서 query 와 관련된 문서를 찾아 제목, 첫 부분 요약, 주소를 돌려줍니다. 용어의 뜻이나 사람, 기업, 기술의 일반 정보를 물을 때 씁니다."""
    params = {"action": "query", "format": "json", "formatversion": 2,  # JSON 으로 받습니다
              "generator": "search", "gsrsearch": query, "gsrlimit": count,  # 검색 결과 상위 count 개
              "prop": "extracts",  # 문서마다 요약 글을 함께 받습니다
              "exintro": 1, "explaintext": 1, "exsentences": 2}  # 첫 부분에서 두 문장만, HTML 없이
    try:
        response = requests.get(API_URL, params=params, headers=make_headers(), timeout=10)
    except requests.RequestException:
        return "위키백과에 연결하지 못했습니다. 인터넷 연결을 확인하고 잠시 뒤 다시 시도합니다."
    if response.status_code == 429:  # 요청 한도를 넘음
        return "위키백과 요청이 많아 잠시 막혔습니다. 지금은 위키백과 결과 없이 답하고, 1분 뒤 다시 물어봅니다. wiki_tools.WIKI_CONTACT 에 내 GitHub 주소를 적었는지 확인합니다."
    if response.status_code != 200:
        return f"위키백과가 응답하지 않았습니다(상태 코드 {response.status_code}). 잠시 뒤 다시 시도합니다."
    pages = response.json().get("query", {}).get("pages", [])
    if not pages:
        return f"위키백과에서 '{query}' 와 맞는 문서를 찾지 못했습니다. 더 짧은 낱말로 다시 찾아 봅니다."
    pages = sorted(pages, key=lambda page: page.get("index", 0))  # 검색 순위대로
    lines = [f"[{number}] {page['title']}: {page.get('extract', '').strip()} (https://ko.wikipedia.org/wiki/{page['title'].replace(' ', '_')})"
             for number, page in enumerate(pages, start=1)]
    return "\n".join(lines)


search_wikipedia.handle_validation_error = "찾을 문서 수는 1 이상 5 이하 정수입니다."  # 인자 검사에 걸리면 예외 대신 이 문장을 돌려줍니다
