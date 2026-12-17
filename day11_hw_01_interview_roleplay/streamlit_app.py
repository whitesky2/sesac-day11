"""Streamlit 대화 화면 기본 예시: Solar 가 면접관이 되어 대화합니다. 5단계에서 답을 만드는 자리에 4단계 그래프를 연결하고, 사이드바에 새 세션과 세션 목록을 둡니다.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import os
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values
from langchain_upstage import ChatUpstage

HERE = Path(__file__).resolve().parent  # 이 과제 폴더. 실행한 위치가 아니라 이 파일 위치를 기준으로 삼습니다


def load_env():
    """이 폴더에서 위로 올라가며 저장소 맨 위(.env 와 pyproject.toml 이 함께 있는 폴더)의 .env 를 읽어 환경 변수로 둡니다."""
    folders = [HERE, *HERE.parents]  # 이 폴더부터 맨 위 폴더까지
    tops = [folder for folder in folders if (folder / ".env").is_file() and (folder / "pyproject.toml").is_file()]  # 저장소 맨 위
    nearest = [folder for folder in folders if (folder / ".env").is_file()]  # 맨 위를 못 찾으면 가장 가까운 위쪽 .env
    for folder in (tops or nearest)[:1]:  # 찾은 폴더 하나의 .env 만 읽습니다
        for key, value in dotenv_values(folder / ".env").items():
            if value:  # 빈 값은 쓰지 않습니다
                os.environ[key] = value


load_env()

SYSTEM_PROMPT = "너는 신입 지원자를 면접하는 면접관이다. 한 번에 질문 하나만 하고, 지원자가 답하면 짧게 반응한 뒤 다음 질문을 한다. 한국어로 두세 문장으로 답한다."


@st.cache_resource  # 앱이 켜져 있는 동안 한 번만 실행해 모델을 다시 만들지 않습니다
def load_llm():
    """대화에 쓸 Solar 모델을 만듭니다."""
    return ChatUpstage(model="solar-mini-4-5",                # 답을 만들 채팅 모델 이름
                       base_url="https://api.upstage.ai/v1")  # 수업에서 쓰는 주소


def make_reply(messages):
    """대화 기록을 받아 면접관의 답을 돌려줍니다."""
    # TODO 5단계: 아래 두 줄 대신 4단계의 체크포인터를 단 그래프를 부릅니다. 고른 세션의 thread_id 는 st.session_state 에 둡니다. 지난 대화와 회사, 직무, 면접관, 라운드, 점수는 그 thread_id 로 체크포인터에서 불러오므로 마지막 말만 그래프에 넘깁니다
    history = [("system", SYSTEM_PROMPT)] + [(m["role"], m["content"]) for m in messages]  # 시스템 지시 뒤에 지난 대화를 잇습니다
    return load_llm().invoke(history).content  # Solar 의 답 글


st.set_page_config(page_title="면접 롤플레잉",      # 브라우저 탭에 보이는 제목
                   page_icon=":material/record_voice_over:")  # 브라우저 탭에 보이는 아이콘
st.title("면접 롤플레잉")  # 화면 맨 위 제목
st.caption("지금은 Solar 가 그래프 없이 답합니다. 라운드와 점수를 세지 않고, 브라우저를 새로 고치면 대화가 사라집니다.")

missing = [name for name in ("UPSTAGE_API_KEY", "TIMELY_API_KEY") if not os.getenv(name)]  # 값을 화면에 보이지 않고 있는지만 확인합니다
if missing:  # TIMELY_API_KEY 는 Jev 분류 노드를 연결하면 씁니다
    st.warning(f"저장소 맨 위 .env 에 {', '.join(missing)} 를 적고 앱을 다시 켭니다.")
    st.stop()

# TODO 5단계: 사이드바(st.sidebar)에 회사와 직무 입력, 새 세션을 여는 "새 세션" 버튼, 세션 목록을 둡니다. 세션 목록은 checkpoint.db 의 세션 목록 테이블(thread_id, 회사, 직무, 면접관, 만든 때)에서 읽고, 라운드는 각 세션의 저장된 상태에서 읽어 "회사 · 직무 · 면접관 · 라운드 n/5 · 만든 때" 로 보입니다

if "messages" not in st.session_state:  # 처음 열 때만 빈 대화 기록을 만듭니다
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 입니다

with st.chat_message("assistant"):  # 말풍선을 쓰는 쪽. assistant 는 면접관, user 는 나입니다
    st.markdown("연습할 회사와 직무를 말하고, 기술, 인성, 압박 면접관 가운데 하나를 골라 말하면 면접을 시작합니다.")

# TODO 5단계: 목록에서 세션을 고르면 체크포인터에 저장된 그 세션의 메시지로 지난 대화를 다시 그립니다
for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 다시 보입니다
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("예: ○○ 회사 △△ 직무로 압박 면접 시작해 줘")  # 입력 칸에 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})  # 내 말을 대화 기록에 더합니다
    with st.chat_message("user"):
        st.markdown(question)  # 내 말 말풍선
    with st.chat_message("assistant"):
        with st.spinner("면접관이 답을 만들고 있습니다"):  # 답을 기다리는 동안 도는 표시
            reply = make_reply(st.session_state.messages)
        st.markdown(reply)  # 답 말풍선
    st.session_state.messages.append({"role": "assistant", "content": reply})  # 답도 기록에 더해 다음 화면에 다시 보입니다
