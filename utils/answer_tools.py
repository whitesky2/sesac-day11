from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_upstage import ChatUpstage

load_dotenv(".env", override=True)
llm = ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1", temperature=0)
ANSWER_RULE = "아래 [근거]에 적힌 내용만으로 답한다. 답 맨 끝 줄에 사용한 근거의 쪽 번호를 적는다."


def answer_with_chunks(question, docs, rule=ANSWER_RULE):
    """검색한 청크(docs)만 근거로 답하고, 답과 쪽 번호 목록을 돌려줍니다."""
    parts = []
    for n, doc in enumerate(docs, start=1):
        parts.append(f"[근거 {n}, 쪽 {doc.metadata['page']}]\n{doc.page_content}")
    context = "\n\n".join(parts)
    messages = [SystemMessage(rule), HumanMessage(f"[근거]\n{context}\n\n질문: {question}")]
    response = llm.invoke(messages)
    pages = []
    for doc in docs:
        if doc.metadata["doc_type"] == "사업보고서" and doc.metadata["page"] not in pages:
            pages.append(doc.metadata["page"])
    return response, pages
