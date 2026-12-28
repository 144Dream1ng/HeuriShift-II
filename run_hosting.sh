#!/usr/bin/env bash
# 갈 수 있는 단계까지 실행하고, 결과를 GitHub(또는 구글 드라이브)에 올린 뒤 호스팅을 끈다.
#   계획 동결 전: dataset(학습 퍼즐이 없을 때만), verify, budget, dryrun
#   계획 동결 뒤: verify, generate, train, select, quality, freeze, 모델 동결 커밋, final, analyses, timing
# 다시 실행하면 끝난 단계를 건너뛴다. 설정 방법은 README.md의 '리눅스 호스팅'에 있다.
set -uo pipefail
cd "$(dirname "$0")" || exit 1

PY=${PY:-.venv/bin/python}
BRANCH=${BRANCH:-claude/hosting-results}  # 결과를 올릴 GitHub 브랜치
DRIVE=${DRIVE:-}                        # 'gdrive:폴더'처럼 rclone 원격을 적으면 GitHub 대신 거기에 올린다
JOBS=${JOBS:-4}                         # 탐색 스레드 수
SR_JOBS=${SR_JOBS:-4}                   # PySR 프로세스 수, 하나당 메모리 약 1.5GB
STOP_CMD=${STOP_CMD:-}                  # 호스팅을 끄는 명령. 비우면 shutdown, 끄지 않으려면 true
STOP_DELAY=${STOP_DELAY:-120}           # 끄기 전에 기다리는 시간(초)
UPLOAD_EVERY=${UPLOAD_EVERY:-900}       # 실행 중 올리는 간격(초)
UPLOAD_RETRY=${UPLOAD_RETRY:-300}       # 마지막 업로드가 실패했을 때 다시 시도하는 간격(초)

# 호스팅을 껐다 켜도 남도록 Julia 패키지를 가상환경 안에 둔다.
export JULIA_DEPOT_PATH=${JULIA_DEPOT_PATH:-$PWD/.venv/julia_depot:}
export PATH="$PWD/.venv/bin:$PATH"      # setup_hosting.sh가 rclone을 여기에 둔다
if [ -n "${RUNPOD_POD_ID:-}" ]; then
    export RCLONE_CONFIG=${RCLONE_CONFIG:-/workspace/rclone.conf}
fi

R=results/plan2
H=work/hosting                          # 로그, 상태, 저장소 묶음
LOCK=${TMPDIR:-/tmp}/heurishift2        # 네트워크 디스크를 피해 로컬에 둔다
SENT=refs/hosting/sent                  # 마지막으로 올린 커밋
CURRENT=준비
RAN=0

say() { echo "[$(date '+%F %T')] $*"; }
die() { say "시작하지 않았습니다. $*"; exit 1; }     # 호스팅은 켜 둔다

publish() {                             # 지금 커밋에 결과와 work를 얹어 BRANCH에 올린다. 작업 폴더의 커밋은 그대로 둔다
    local -x GIT_INDEX_FILE=$LOCK.index
    local old tree new
    old=$(git rev-parse -q --verify "$SENT")
    rm -f "$GIT_INDEX_FILE" "$GIT_INDEX_FILE.lock"
    git read-tree HEAD && git add -f -- "$R" work && tree=$(git write-tree) || return 1
    new=$(git -c user.name=hosting -c user.email=hosting@localhost commit-tree "$tree" \
        ${old:+-p "$old"} -p HEAD -m "호스팅 결과 $(date '+%F %T')") || return 1
    git push -q origin "$new:refs/heads/$BRANCH" && git update-ref "$SENT" "$new"
}

upload() (                              # 한 번에 하나만 올린다
    flock 8
    cp -f run.log "$H/run.log"
    if [ -n "$DRIVE" ]; then
        rclone copy "$R" "$DRIVE/$R" && rclone copy work "$DRIVE/work"
    else
        publish
    fi
) 8>"$LOCK.upload"

uploaded() {                            # 올린 결과가 여기 있는 결과와 같은지 확인한다
    if [ -n "$DRIVE" ]; then
        rclone check --one-way "$R" "$DRIVE/$R"
        return
    fi
    git fetch -q origin "+refs/heads/$BRANCH:$SENT.check" &&
        [ "$(git rev-parse "$SENT.check")" = "$(git rev-parse "$SENT")" ] &&
        find "$R" -type f | LC_ALL=C sort >"$LOCK.files" &&
        git hash-object --no-filters --stdin-paths <"$LOCK.files" | paste - "$LOCK.files" >"$LOCK.here" &&
        git -c core.quotePath=false ls-tree -r "$SENT.check" -- "$R" |
            sed 's/^[^ ]* [^ ]* //' | LC_ALL=C sort -k2 >"$LOCK.there" &&
        [ -s "$LOCK.here" ] && cmp -s "$LOCK.here" "$LOCK.there"
}

stage() {                               # stage <완료를 뜻하는 파일 또는 ''> <단계> [옵션]
    local finished=$1
    shift
    if [ -n "$finished" ] && [ -e "$finished" ]; then
        say "이미 끝난 단계: $1"
        return 0
    fi
    CURRENT=$1
    say "시작: $1"
    "$PY" -m heurishift2 "$@" || return 1
    [ -z "$finished" ] || RAN=1
}

commit() {                              # commit <메시지> <경로...>
    CURRENT="커밋($1)"
    git add -- "${@:2}" || return 1
    git diff --cached --quiet || git commit -q -m "$1" || return 1
    git bundle create "$H/repository.bundle" HEAD 2>/dev/null
}

before_freeze() {
    stage "$R/training/rows.npz" dataset --jobs "$JOBS" &&
    stage '' verify --jobs "$JOBS" &&
    stage "$R/budget/decision.json" budget --sr-jobs "$SR_JOBS" || return 1
    # 중간에 끊긴 시험 실행은 이어서 할 수 없으므로 지우고 다시 만든다.
    [ -e "$R/dryrun/timing.csv" ] || rm -rf "$R/dryrun"
    stage "$R/dryrun/timing.csv" dryrun --jobs "$JOBS" --sr-jobs "$SR_JOBS"
}

after_freeze() {
    stage '' verify --jobs "$JOBS" &&
    stage "$R/main/generation.json" generate --jobs "$JOBS" &&
    stage "$R/main/training.json" train --jobs "$JOBS" --sr-jobs "$SR_JOBS" &&
    stage "$R/main/selected.json" select --jobs "$JOBS" &&
    stage "$R/main/quality.json" quality --jobs "$JOBS" &&
    stage "$R/main/model.json" freeze --jobs "$JOBS" &&
    commit "모델 동결" "$R/budget" "$R/main" &&
    stage "$R/main/verdict.json" final --jobs "$JOBS" &&
    stage "$R/main/analyses.csv" analyses --jobs "$JOBS" &&
    stage "$R/main/timing.csv" timing --jobs "$JOBS" &&
    commit "본실험 결과" "$R"
}

mkdir -p "$H"
exec > >(tee -a run.log) 2>&1
exec 9>"$LOCK.run"
flock -n 9 || die "이미 실행 중입니다."

# ---- 시작하기 전에 확인 ----
[ -x "$PY" ] || die "$PY 이 없습니다. 'bash setup_hosting.sh'를 먼저 실행하세요."
if [ -n "$DRIVE" ]; then
    command -v rclone >/dev/null || die "rclone이 없습니다. 'bash setup_hosting.sh'를 먼저 실행하세요."
    rclone mkdir "$DRIVE" || die "구글 드라이브($DRIVE)에 쓸 수 없습니다. 'rclone config'를 확인하세요."
else
    git fetch -q origin "+refs/heads/$BRANCH:$SENT" 2>/dev/null    # 처음에는 브랜치가 없다
    upload && uploaded || die "GitHub의 $BRANCH 브랜치에 쓸 수 없습니다. 저장소 열쇠를 확인하세요."
fi
if [ -n "${RUNPOD_POD_ID:-}" ]; then     # Runpod은 끌 때 /workspace 밖을 지운다
    case $PWD in /workspace/*) ;; *) die "Runpod에서는 저장소를 /workspace 안에 받아야 합니다." ;; esac
    mountpoint -q /workspace || die "/workspace에 네트워크 볼륨이 없습니다. 끄면 결과가 지워집니다."
    if [ -z "$STOP_CMD" ]; then          # runpodctl은 이미지마다 명령이 달라 API를 직접 부른다
        api=https://api.runpod.io/v2/pods/$RUNPOD_POD_ID
        curl -fsS -m 30 -o /dev/null -H "Authorization: Bearer ${RUNPOD_API_KEY:-}" "$api" ||
            die "Runpod API를 쓸 수 없습니다. 종료 명령을 STOP_CMD에 넣으세요."
        # 열쇠는 로그에 남지 않게 실행할 때 읽는다.
        STOP_CMD="curl -fsS -m 30 --retry 5 --retry-connrefused -o /dev/null -H \"Authorization: Bearer \$RUNPOD_API_KEY\" -H 'Content-Type: application/json' -d '{\"action\":\"stop\"}' $api/action"
    fi
elif [ -z "$STOP_CMD" ]; then
    [ -d /run/systemd/system ] || die "컨테이너에서는 shutdown으로 꺼지지 않습니다. 호스팅의 종료 명령을 STOP_CMD에 넣으세요."
    if [ "$(id -u)" = 0 ]; then
        STOP_CMD="shutdown -h now"
    else
        sudo -n true 2>/dev/null || die "비밀번호 없이 sudo를 쓸 수 없습니다. 종료 명령을 STOP_CMD에 넣으세요."
        STOP_CMD="sudo -n shutdown -h now"
    fi
fi
plan=$("$PY" -c 'from heurishift2 import config, freeze
print("frozen" if freeze.plan_is_frozen(config.PLAN.read_text(encoding="utf-8")) else "open")' | tr -d '\r')
case $plan in
    open) stages=before_freeze ;;
    frozen)
        stages=after_freeze
        "$PY" -c 'from heurishift2 import freeze; freeze.require_plan()' || die "동결 상태를 확인하세요."
        [ -e "$R/budget/decision.json" ] || die "$R/budget/decision.json이 없습니다."
        git config user.email >/dev/null && git config user.name >/dev/null ||
            die "모델 동결 커밋에 쓸 git config user.name과 user.email을 설정하세요." ;;
    *) die "계획서의 동결 상태를 읽지 못했습니다." ;;
esac
"$PY" -m pytest -q || die "테스트가 실패했습니다."

# ---- 실행 ----
say "준비를 마쳤습니다. 끝나면 '$STOP_CMD'로 호스팅을 끕니다."
(while sleep "$UPLOAD_EVERY"; do upload || say "중간 업로드 실패. 다음에 다시 시도합니다."; done) 9>&- &
uploader=$!
trap 'kill "$uploader" 2>/dev/null' EXIT

if $stages; then
    if [ $stages = before_freeze ]; then
        result="완료: 계획 동결 전 단계가 끝났습니다. 다음은 계획서에 max_evals를 적고 동결 커밋을 하는 일입니다."
    else
        result="완료: 최종 판정과 필수 보조 분석까지 끝났습니다."
    fi
else
    result="실패: $CURRENT 단계에서 멈췄습니다. run.log를 확인하세요."
fi
kill "$uploader" 2>/dev/null
say "$result"
echo "[$(date '+%F %T')] $result" >"$H/status.txt"

# ---- 업로드와 종료 ----
for attempt in 1 2 3 4 5 6; do
    if upload && uploaded; then
        say "업로드를 확인했습니다: ${DRIVE:-GitHub $BRANCH}"
        if [ "$RAN" = 0 ] && [ "${result%%:*}" = 완료 ]; then
            say "새로 실행한 단계가 없어 호스팅을 켜 둡니다."
            exit 0
        fi
        say "$STOP_DELAY초 뒤 호스팅을 끕니다. 취소하려면 이 스크립트를 멈추세요."
        sleep "$STOP_DELAY"
        bash -c "$STOP_CMD" || { say "종료 명령이 실패했습니다. 호스팅을 직접 끄세요."; exit 1; }
        exit 0
    fi
    say "업로드 실패 ($attempt/6)"
    [ "$attempt" = 6 ] || sleep "$UPLOAD_RETRY"
done
if [ -n "${RUNPOD_POD_ID:-}" ]; then
    say "결과를 올리지 못했습니다. 네트워크 볼륨에는 남아 있으므로 서버를 끕니다."
    bash -c "$STOP_CMD" || say "종료 명령이 실패했습니다. 호스팅을 직접 끄세요."
else
    say "결과를 올리지 못해 호스팅을 켜 둡니다. 결과를 옮긴 뒤 직접 끄세요."
fi
exit 1
