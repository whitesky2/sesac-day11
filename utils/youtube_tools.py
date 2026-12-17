"""노트북이 가져와 씁니다. 이 파일은 고치지 않습니다.

11일차 제공 도구: 10일차 노트북 01 응용 2 에서 만든 유튜브 영상 검색 도구(search_videos)와 상세 조회 도구(get_video_details)입니다.
키는 저장소 맨 위 .env 의 YOUTUBE_API_KEY 를 씁니다(노트북 준비 셀의 load_env() 가 먼저 읽어 둡니다).
검색은 하루 100번까지라 같은 검색을 되풀이하지 않습니다.
"""

import os
import re

import requests
from langchain_core.tools import tool

YT_URL = "https://www.googleapis.com/youtube/v3"  # 유튜브 Data API 주소(뒤에 /search, /videos 를 붙입니다)


@tool
def search_videos(query: str, count: int = 3) -> str:
    """검색어로 유튜브 영상을 찾아 영상 id, 제목, 채널, 올린 날을 돌려줍니다. 주제에 맞는 영상을 찾을 때 씁니다."""
    search_params = {"part": "snippet", "q": query, "type": "video", "maxResults": count, "regionCode": "KR", "relevanceLanguage": "ko", "key": os.getenv("YOUTUBE_API_KEY", "")}
    response = requests.get(YT_URL + "/search", params=search_params, timeout=10)
    if response.status_code != 200:  # 키 문제나 할당량이면 예외 대신 안내 문장
        return f"유튜브 검색에 실패했습니다(상태 코드 {response.status_code}). .env 의 YOUTUBE_API_KEY 와 하루 할당량 확인이 필요합니다."
    items = response.json()["items"]  # 찾은 영상 목록
    if not items:  # 찾은 영상이 없으면 안내 문장
        return f"'{query}' 로 찾은 영상이 없습니다. 더 짧은 검색어로 다시 찾아 봅니다."
    lines = []
    for item in items:
        snippet = item["snippet"]  # 제목, 채널, 올린 날이 든 부분
        lines.append(f"{item['id']['videoId']} | {snippet['title']} | {snippet['channelTitle']} | {snippet['publishedAt'][:10]}")  # 올린 날은 앞 10자(YYYY-MM-DD)
    return "\n".join(lines)


@tool
def get_video_details(video_ids: str) -> str:
    """쉼표로 이은 영상 id 로 영상마다 조회수, 좋아요, 댓글 수, 길이(분), 설명 앞부분을 돌려줍니다. 영상의 반응이나 내용을 볼 때 씁니다."""
    detail_params = {"part": "snippet,statistics,contentDetails", "id": video_ids, "key": os.getenv("YOUTUBE_API_KEY", "")}  # snippet 은 제목과 설명, statistics 는 숫자, contentDetails 는 길이
    response = requests.get(YT_URL + "/videos", params=detail_params, timeout=10)
    if response.status_code != 200:  # 키 문제나 할당량이면 예외 대신 안내 문장
        return f"유튜브 상세 조회에 실패했습니다(상태 코드 {response.status_code}). .env 의 YOUTUBE_API_KEY 확인이 필요합니다."
    blocks = []
    for item in response.json()["items"]:  # 영상 id 마다 한 건
        snippet, stats = item["snippet"], item["statistics"]  # 제목과 설명, 숫자(글로 옵니다)
        parts = re.findall(r"(\d+)([HMS])", item["contentDetails"]["duration"])  # "PT6M46S" 에서 [("6", "M"), ("46", "S")]
        minutes = sum(int(number) * {"H": 60, "M": 1, "S": 1 / 60}[unit] for number, unit in parts)  # 시, 분, 초를 분으로 더합니다
        blocks.append(f"영상 id: {item['id']}\n제목: {snippet['title']}\n채널: {snippet['channelTitle']}\n조회수 {stats['viewCount']}, 좋아요 {stats.get('likeCount', '숨김')}, 댓글 {stats.get('commentCount', '막힘')}, 길이 {minutes:.1f}분\n설명: {' '.join(snippet['description'].split())[:200]}")  # 설명은 줄바꿈을 빈칸으로 바꾸고 앞 200자만
    return "\n\n".join(blocks) if blocks else "그 영상 id 로 찾은 영상이 없습니다. search_videos 가 돌려준 영상 id 를 넣습니다."
