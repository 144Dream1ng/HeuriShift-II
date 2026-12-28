#!/usr/bin/env bash
# 리눅스 서버에 실험 환경을 설치하고 테스트한다. 도중에 끊기면 다시 실행하면 된다.
# 모두 저장소 안의 .venv에 설치하므로 서버를 껐다 켜도 남는다.
set -euo pipefail
cd "$(dirname "$0")"

RCLONE=1.76.1
RCLONE_SHA256=76e009a1d5d9325eeec3f9e0f6140c48f7b06a8cc66cec4d8ce8f1024ffa6c31

die() { echo "설치를 멈췄습니다. $*" >&2; exit 1; }

if [ -n "${RUNPOD_POD_ID:-}" ]; then     # Runpod은 끌 때 /workspace 밖을 지운다
    case $PWD in /workspace/*) ;; *) die "저장소를 /workspace 안에 받아야 합니다." ;; esac
    mountpoint -q /workspace || die "/workspace에 네트워크 볼륨이 없습니다."
fi
[ "$(uname -m)" = x86_64 ] || die "x86_64 서버가 필요합니다."
command -v python3.12 >/dev/null || die "python3.12가 없습니다."

echo "[1/4] Python 패키지"
[ -x .venv/bin/python ] || python3.12 -m venv .venv
.venv/bin/python -m pip install -q -r requirements.txt

echo "[2/4] rclone"
if ! .venv/bin/rclone version >/dev/null 2>&1; then
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    curl -fsSL -o "$tmp/rclone.zip" \
        "https://downloads.rclone.org/v$RCLONE/rclone-v$RCLONE-linux-amd64.zip"
    echo "$RCLONE_SHA256  $tmp/rclone.zip" | sha256sum -c --quiet - || die "rclone 파일이 다릅니다."
    .venv/bin/python -m zipfile -e "$tmp/rclone.zip" "$tmp"
    install -m 755 "$tmp/rclone-v$RCLONE-linux-amd64/rclone" .venv/bin/rclone
fi

echo "[3/4] Julia와 PySR (몇 분 걸린다)"
export JULIA_DEPOT_PATH="$PWD/.venv/julia_depot:"
.venv/bin/python -c '
import pysr
text = lambda code: pysr.jl.seval(f"string({code})")
print("PySR", pysr.__version__, "/ SymbolicRegression.jl",
      text("pkgversion(SymbolicRegression)"), "/ Julia", text("VERSION"))'

echo "[4/4] 테스트"
.venv/bin/python -m pytest -q
echo "설치를 마쳤습니다. 다음은 README의 '구글 드라이브 연결'입니다."
