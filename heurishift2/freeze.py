"""The two freezes (section 8). Commands of the main run refuse to start without them."""
from hashlib import sha256
import re
import subprocess

from . import config as C


def git(*args):
    return subprocess.run(["git", "-C", str(C.ROOT), *args], capture_output=True, text=True,
                          encoding="utf-8")


def code_hash():
    h = sha256()
    for path in sorted((C.ROOT/"heurishift2").glob("*.py")):
        h.update(path.name.encode()+b"\0"+path.read_bytes().replace(b"\r\n", b"\n")+b"\0")
    return h.hexdigest()


def committed(path):
    """Tracked and identical to HEAD."""
    name = path.relative_to(C.ROOT).as_posix()
    return bool(git("ls-files", "--", name).stdout.strip()) \
        and not git("status", "--porcelain", "--", name).stdout.strip()


def plan_is_frozen(text):
    """'**상태** · v1.0, 동결 ...' counts; '동결 전' does not."""
    status = re.search(r"^\*\*상태\*\*(.*)$", text, re.M)
    return bool(status) and "동결" in status[1] and "동결 전" not in status[1]


def require_plan():
    if not (plan_is_frozen(C.PLAN.read_text(encoding="utf-8")) and committed(C.PLAN)):
        raise SystemExit("계획이 아직 동결되지 않았습니다. 상태를 '동결'로 바꾸고 커밋한 뒤 실행하세요.")
    if not committed(C.ROOT/"heurishift2"):
        raise SystemExit("커밋하지 않은 코드 변경이 있습니다.")


def require_model(path):
    from .data import read_json
    if not path.exists() or not committed(path):
        raise SystemExit(f"모델 동결 파일이 커밋되지 않았습니다: {path.relative_to(C.ROOT)}")
    model = read_json(path)
    if model["code_sha256"] != code_hash() or not committed(C.ROOT/"heurishift2"):
        raise SystemExit("모델을 동결한 뒤 코드가 바뀌었습니다.")
    return model
