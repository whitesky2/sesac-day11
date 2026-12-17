"""노트북이 가져와 씁니다. 이 파일은 고치지 않습니다.

11일차 제공 도구: 할 일을 SQLite(todos.db)에 등록, 조회, 수정, 삭제하는 도구 넷입니다.
add_todo, list_todos 는 10일차 노트북 02 응용 2 의 도구와 같은 일을 하고, 수정과 삭제를 위해 할 일마다 번호를 함께 돌려줍니다.
도구가 불릴 때마다 DB 파일을 열고 닫습니다(에이전트가 다른 스레드에서 도구를 불러도 됩니다).
"""

import re
import sqlite3

from langchain_core.tools import tool

TODO_DB = "todos.db"  # 노트북과 같은 폴더에 생기는 DB 파일


def _connect():
    """DB 파일을 열고, 할 일 테이블이 없으면 만듭니다."""
    conn = sqlite3.connect(TODO_DB)
    conn.execute("CREATE TABLE IF NOT EXISTS todos (id INTEGER PRIMARY KEY, date TEXT, task TEXT)")  # 번호, 날짜, 할 일
    return conn


def reset_todos():
    """수업 예시를 처음부터 하려고 할 일을 모두 지웁니다."""
    conn = _connect()
    conn.execute("DELETE FROM todos")
    conn.commit()
    conn.close()


@tool
def add_todo(date: str, task: str) -> str:
    """date(YYYY-MM-DD) 날짜에 할 일 task 를 등록하고 번호를 알려 줍니다. 할 일을 등록하거나 저장해 달라고 할 때 씁니다."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):  # YYYY-MM-DD 꼴이 아니면 저장하지 않고 안내 문장
        return "날짜 형식이 올바르지 않습니다. YYYY-MM-DD 형식이 필요합니다."
    conn = _connect()
    cursor = conn.execute("INSERT INTO todos (date, task) VALUES (?, ?)", (date, task))
    conn.commit()
    conn.close()
    return f"{cursor.lastrowid}번 할 일로 {date}에 '{task}'를 등록했습니다."


@tool
def list_todos(date: str = "") -> str:
    """등록한 할 일을 번호와 함께 날짜순으로 돌려줍니다. date(YYYY-MM-DD)를 주면 그날 할 일만, 비워 두면 전체를 돌려줍니다. 할 일 목록을 물을 때 씁니다."""
    conn = _connect()
    if date:  # 날짜를 주면 그날 할 일만
        rows = conn.execute("SELECT id, date, task FROM todos WHERE date = ? ORDER BY id", (date,)).fetchall()
    else:  # 날짜가 없으면 전체를 날짜순으로
        rows = conn.execute("SELECT id, date, task FROM todos ORDER BY date, id").fetchall()
    conn.close()
    if not rows:
        return "등록된 할 일이 없습니다."
    return "\n".join(f"{todo_id}번 {row_date} {task}" for todo_id, row_date, task in rows)


@tool
def update_todo(todo_id: int, date: str = "", task: str = "") -> str:
    """번호(todo_id)로 할 일을 찾아 날짜(YYYY-MM-DD)나 내용(task)을 바꿉니다. 비워 둔 것은 그대로 둡니다. 할 일을 고치거나 바꿔 달라고 할 때 씁니다."""
    if date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        return "날짜 형식이 올바르지 않습니다. YYYY-MM-DD 형식이 필요합니다."
    conn = _connect()
    row = conn.execute("SELECT date, task FROM todos WHERE id = ?", (todo_id,)).fetchone()
    if row is None:  # 없는 번호는 예외 대신 안내 문장
        conn.close()
        return f"{todo_id}번 할 일이 없습니다. list_todos 로 번호 확인이 필요합니다."
    new_date, new_task = date or row[0], task or row[1]
    conn.execute("UPDATE todos SET date = ?, task = ? WHERE id = ?", (new_date, new_task, todo_id))
    conn.commit()
    conn.close()
    return f"{todo_id}번 할 일을 {new_date} '{new_task}'로 바꿨습니다."


@tool
def delete_todo(todo_id: int) -> str:
    """번호(todo_id)로 할 일을 지웁니다. 할 일을 지우거나 취소해 달라고 할 때 씁니다."""
    conn = _connect()
    deleted = conn.execute("DELETE FROM todos WHERE id = ?", (todo_id,)).rowcount
    conn.commit()
    conn.close()
    if not deleted:
        return f"{todo_id}번 할 일이 없습니다. list_todos 로 번호 확인이 필요합니다."
    return f"{todo_id}번 할 일을 지웠습니다."
