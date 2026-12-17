# 9일차에 완성한 함수입니다. 고치지 않습니다
from utils.answer_tools import answer_with_chunks
from utils.grounded_tools import DEFAULT_THRESHOLD, UNKNOWN, judge_grounded
from utils.rag_tools import search_chunks


def answer_with_evidence(question, threshold=DEFAULT_THRESHOLD, company=None):
    """근거가 있을 때만 답하고, 없으면 확인 불가를 돌려줍니다."""
    # 단계 1: company 인자와 같은 기업의 사업보고서 청크를 의미 검색으로 상위 3개 찾아 found 에 담고, docs 에는 청크만 담습니다. 청크가 없으면 (UNKNOWN, [], []) 를 돌려줍니다
    found = search_chunks(question, k=3, doc_type="사업보고서", company=company)
    docs = [doc for doc, similarity in found]
    if not found:
        return UNKNOWN, [], []
    # 단계 2: found 의 1위 유사도가 threshold 보다 낮으면 (UNKNOWN, [], docs) 를 돌려줍니다
    if found[0][1] < threshold:
        return UNKNOWN, [], docs
    # 단계 3: answer_with_chunks 로 답(response)과 쪽 번호 목록(pages)을 만듭니다
    response, pages = answer_with_chunks(question, docs)
    # 단계 4: judge_grounded 로 판정하고, 판정이 근거 있음이 아니면(판정을 읽지 못한 경우 포함) (UNKNOWN, [], docs) 를 돌려줍니다
    verdict = judge_grounded(question, response.content, docs)
    if verdict is None or verdict.verdict != "근거 있음":
        return UNKNOWN, [], docs
    # 단계 5: (답 글, 쪽 번호 목록, 찾은 문서 목록) 을 돌려줍니다
    return response.content, pages, docs