"""노트북이 가져와 씁니다. 이 파일은 고치지 않습니다.

10일차 기초 도구: 오늘부터 어느 날까지 남은 날을 세는 도구 days_until 과 그 달의 공휴일을 찾는 도구 find_holidays 입니다.

- HOLIDAYS 는 2026년 12월 25일과 2027년 관공서 공휴일(대체공휴일 포함)입니다.
  출처: 우주항공청 "2027년 월력요항"의 국경일과 공휴일 표(한국천문연구원 천문우주지식정보 누리집, 2026-12-09 확인).
- 실패(형식이 틀린 날짜, 없는 날짜, 범위 밖의 달)는 예외 대신 안내 문장으로 돌려줍니다.
- TODAY 는 기준 날짜입니다. None 이면 실행한 날의 날짜를 씁니다.
"""

import calendar
import re
from datetime import date

from langchain_core.tools import tool
from pydantic import BaseModel, Field

TODAY = None  # None 이면 실행한 날의 날짜를 씁니다

HOLIDAYS = [
    {"date": "2026-12-25", "name": "기독탄신일"},
    {"date": "2027-01-01", "name": "1월 1일"},
    {"date": "2027-02-06", "name": "설날 전날"},
    {"date": "2027-02-07", "name": "설날"},
    {"date": "2027-02-08", "name": "설날 다음 날"},
    {"date": "2027-02-09", "name": "대체공휴일(설날)"},
    {"date": "2027-03-01", "name": "3·1절"},
    {"date": "2027-05-01", "name": "노동절"},
    {"date": "2027-05-03", "name": "대체공휴일(노동절)"},
    {"date": "2027-05-05", "name": "어린이날"},
    {"date": "2027-05-13", "name": "부처님오신날"},
    {"date": "2027-06-06", "name": "현충일"},
    {"date": "2027-07-17", "name": "제헌절"},
    {"date": "2027-07-19", "name": "대체공휴일(제헌절)"},
    {"date": "2027-08-15", "name": "광복절"},
    {"date": "2027-08-16", "name": "대체공휴일(광복절)"},
    {"date": "2027-09-14", "name": "추석 전날"},
    {"date": "2027-09-15", "name": "추석"},
    {"date": "2027-09-16", "name": "추석 다음 날"},
    {"date": "2027-10-03", "name": "개천절"},
    {"date": "2027-10-04", "name": "대체공휴일(개천절)"},
    {"date": "2027-10-09", "name": "한글날"},
    {"date": "2027-10-11", "name": "대체공휴일(한글날)"},
    {"date": "2027-12-25", "name": "기독탄신일"},
    {"date": "2027-12-27", "name": "대체공휴일(기독탄신일)"},
]


@tool
def days_until(target_date: str) -> str:
    """오늘부터 target_date(YYYY-MM-DD)까지 남은 날수를 셉니다. 어느 날까지 며칠 남았는지 물을 때 씁니다."""
    text = str(target_date).strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return "날짜 형식이 올바르지 않습니다. YYYY-MM-DD 형식이 필요합니다."
    year, month, day = (int(part) for part in text.split("-"))
    if not 1 <= month <= 12 or not 1 <= day <= calendar.monthrange(year, month)[1]:
        return f"{text}은 존재하지 않는 날짜입니다. 날짜 확인이 필요합니다."
    left = (date(year, month, day) - (TODAY or date.today())).days  # 그날에서 기준 날짜를 뺀 날수입니다
    if left < 0:
        return f"{text}은 이미 지난 날짜입니다."
    return f"오늘부터 {text}까지 {left}일 남았습니다."


class HolidayInput(BaseModel):
    """공휴일 찾기 도구가 받는 인자입니다."""

    year: int = Field(description="연도(예: 2027)")
    month: int = Field(ge=1, le=12, description="월(1 이상 12 이하)")


@tool(args_schema=HolidayInput)
def find_holidays(year: int, month: int) -> str:
    """그 해 그 달의 공휴일 날짜와 이름을 돌려줍니다. 공휴일 날짜를 물을 때 씁니다."""
    prefix = f"{year}-{month:02d}-"  # 예: 2027-05-
    lines = [item["date"] + " " + item["name"] for item in HOLIDAYS if item["date"].startswith(prefix)]
    if not lines:
        return f"{year}년 {month}월에는 공휴일이 없습니다. 공휴일 자료는 2026년 12월부터 2027년 12월까지입니다."
    return "\n".join(lines)


def _holiday_error(error):
    """인자 검사에 걸린 인자 이름을 보고 안내 문장을 고릅니다(연도와 월에 다른 문장)."""
    wrong = [item["loc"][0] for item in error.errors()]  # 검사에 걸린 인자 이름들
    messages = []
    if "year" in wrong:
        messages.append("연도는 2027 같은 정수입니다.")
    if "month" in wrong:
        messages.append("월은 1 이상 12 이하 정수입니다.")
    return " ".join(messages)


find_holidays.handle_validation_error = _holiday_error  # 인자 검사에 걸리면 예외 대신 이 함수가 돌려준 문장이 돌아갑니다
