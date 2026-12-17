"""주말 과제 도구: 텍스트 파일을 문단 청크로 나눠 Supabase 에 적재합니다.

내 미니 앱 저장소의 루트에 둡니다. db_tools.py, rag_tools.py, answer_tools.py, grounded_tools.py, evidence_tools.py 는 같은 저장소의 utils/ 폴더에 둡니다. 이 파일은 고치지 않습니다.

- 빈 줄로 나뉜 문단 하나가 청크 하나입니다. 문단 번호(1부터)가 page 와 id 에 들어가므로 화면에는 "문단 N"으로 보입니다.
- doc_type 의 기본값은 "사업보고서"입니다. 9일차 answer_with_evidence 가 이 종류의 청크만 찾기 때문입니다.
- company 이름은 8일차에 적재한 기업 이름과 다르게 씁니다. 같은 company 와 doc_type 의 옛 행은 지우고 넣으므로 같으면 8일차 청크가 지워집니다.
- 같은 파일을 다시 적재해도 행 수는 같습니다.
"""

import re
from pathlib import Path

from langchain_core.documents import Document

from utils.db_tools import load_chunks
from utils.rag_tools import get_store


def split_paragraphs(text):
    """빈 줄을 기준으로 글을 문단으로 나눕니다."""
    paragraphs = re.split(r"\n\s*\n", text.replace("\r\n", "\n"))  # 빈 줄이 문단의 경계입니다
    return [paragraph.strip() for paragraph in paragraphs if paragraph.strip()]  # 앞뒤 공백을 지우고 빈 문단은 뺍니다


def load_text(path, company, doc_type="사업보고서"):
    """텍스트 파일을 문단 청크로 나눠 Supabase에 적재합니다."""
    text = Path(path).read_text(encoding="utf-8")
    chunks = []
    for number, paragraph in enumerate(split_paragraphs(text), start=1):
        chunks.append(Document(page_content=paragraph, metadata={"company": company, "doc_type": doc_type, "page": number, "id": number}))  # 문단 번호가 쪽 번호 자리에 들어갑니다
    return load_chunks(get_store(), chunks)
