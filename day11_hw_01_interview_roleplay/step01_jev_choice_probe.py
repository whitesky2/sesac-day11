"""README의 유형 분류와 면접관 선택을 실제 Jev 응답으로 확인하는 작은 시험."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import httpx2
from dotenv import dotenv_values
from langchain_typesafe import Choice, TypeSafeClassifier

HERE = Path(__file__).resolve().parent
MESSAGES = ["압박 면접으로 할래", "잘 모르겠습니다", "결과 보여 줘", "오늘 날씨 어때"]
QUESTIONS = {
    "utterance_type": Choice(
        instructions="면접 롤플레잉 앱에서 사용자가 한 말은 다음 유형 중 무엇인가? 선택지의 정의를 기준으로 하나를 고르세요.",
        criteria={
            "면접": "기술 / 인성 / 압박 면접을 시작하는 요청",
            "채점": "답변한 내용에 대하여 점수 채점을 요구하는 말",
            "결과": "현재까지의 면접 내용에 대하여 결과 조회를 요청하는 말",
            "질문": "면접 관련 질문을 한 내용",
            "잡담": "위 4가지 유형 어디에도 해당하지 않는 말",
        },
    ),
    "interviewer": Choice(
        instructions="사용자가 선택하려는 면접관은 기술, 인성, 압박 중 누구인가? 하나를 고르세요.",
        criteria={
            "기술": "직무 지식, 기술 역량, 문제 해결 과정을 묻는 기술 면접관을 선택하는 요청",
            "인성": "협업, 태도, 가치관, 경험을 묻는 인성 면접관을 선택하는 요청",
            "압박": "날카로운 반박이나 압박 질문을 하는 압박 면접관을 선택하는 요청",
        },
    ),
}


def main():
    root = next(
        folder for folder in [HERE, *HERE.parents]
        if (folder / ".env").is_file() and (folder / "pyproject.toml").is_file()
    )
    # 인증에만 사용하며 키나 .env 내용은 출력하거나 결과 파일에 저장하지 않습니다.
    key = dotenv_values(root / ".env").get("TIMELY_API_KEY") or os.getenv("TIMELY_API_KEY")
    if not key:
        raise SystemExit("TIMELY_API_KEY가 없어 실제 호출을 진행할 수 없습니다.")

    output = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "model": "jev",
        "base_url": "https://api.timelyrouter.ai",
        "context": "각 문장만 입력. 이전 대화·질문·정답 예시는 제공하지 않음.",
        "questions": {name: question.model_dump(mode="json") for name, question in QUESTIONS.items()},
        "results": [],
    }
    destination = HERE / "outputs" / "01-jev-choice-시험결과.json"
    destination.parent.mkdir(exist_ok=True)
    with httpx2.Client(timeout=30) as client:
        jev = TypeSafeClassifier(
            model="jev", api_key=key, base_url=output["base_url"], client=client
        )
        for message in MESSAGES:
            try:
                response = jev.invoke({"state": message, "questions": QUESTIONS})
                record = {"input": message, "response": response.model_dump(mode="json")}
            except Exception as error:
                # 예외 본문에는 요청 정보가 포함될 수 있어 종류와 HTTP 상태만 기록합니다.
                record = {"input": message, "error_type": type(error).__name__}
                error_response = getattr(error, "response", None)
                if error_response is not None:
                    record["http_status"] = getattr(error_response, "status_code", None)
            output["results"].append(record)
            destination.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)
    print(f"결과 저장: {destination}")


if __name__ == "__main__":
    main()
