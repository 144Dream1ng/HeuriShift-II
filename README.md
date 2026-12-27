# HeuriShift-II
Investigating the effects of feature representation, data distribution, and loss functions on symbolic regression-based heuristics for Rush Hour.

연구 질문, 판정 규칙, 자료 분할은 [사전 연구 계획서](PLAN_HEURISHIFT2.md)에 있다. 이 문서는 실험 코드의 실행 방법을 설명한다.

## 설치

Python 3.12와 Git이 필요하다. Julia는 PySR을 처음 불러올 때 가상환경 안에 자동으로 설치된다.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m heurishift2 verify
```

`verify`는 1편의 고정 커밋을 `external/`에 내려받고, 학습 자료와 예행연습 표를 다시 계산해 기록과 비교한다.

### 리눅스 호스팅

본실험은 호스팅에서 실행한다. 최소 코어 4개, 메모리 8GB와 **꺼도 지워지지 않는 디스크**가 필요하다. GPU는 쓰지 않는다. [run_hosting.sh](run_hosting.sh)가 갈 수 있는 단계까지 실행하고, 결과를 구글 드라이브에 올린 뒤 호스팅을 끈다.

**1. 설치**

```bash
export JULIA_DEPOT_PATH="$PWD/.venv/julia_depot:"
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "import pysr"
```

마지막 줄은 Julia를 미리 설치한다. 첫 줄은 Julia 패키지를 가상환경 안에 두어, 호스팅을 껐다 켜도 다시 받지 않게 한다.

**2. 구글 드라이브 연결** · [rclone](https://rclone.org/install/)을 설치하고 `rclone config`로 원격을 만든다. 이름은 `gdrive`, 종류는 `drive`, 권한(scope)은 rclone이 만든 파일만 다루는 `drive.file`로 한다. 호스팅에는 브라우저가 없으므로 자동 설정 질문에 `n`으로 답하고, 화면에 나오는 `rclone authorize` 명령을 브라우저가 있는 PC에서 실행해 나온 코드를 붙여 넣는다. 이 코드는 드라이브 접근 권한이므로 저장소에 넣지 않는다.

**3. 실행**

```bash
nohup bash run_hosting.sh > /dev/null 2>&1 &
tail -f run.log
```

한 번 켤 때 갈 수 있는 곳까지만 간다. 두 번 실행해야 끝난다.

| 실행 | 단계 | 끝난 뒤 할 일 |
|---|---|---|
| 첫 번째 | `verify`, `budget`, `dryrun` | 계획서에 `max_evals`를 적고 동결 커밋. 호스팅을 켜고 `git pull` 뒤 다시 실행 |
| 두 번째 | `verify`, `generate`부터 `freeze`, 모델 동결 커밋, `final`, `analyses`, `timing` | 결과 확인 |

- 드라이브의 `HeuriShift-II` 폴더에 `results/plan2/`와 `work/`를 올린다. 실행 중에는 15분마다, 끝나면 한 번 더 올리고 `results/plan2/`를 원본과 비교한다. 결과는 `work/hosting/status.txt`에 한 줄로, 전체 로그는 `run.log`에 있다.
- 단계가 실패해도 그때까지의 결과와 로그를 올리고 끈다. 다시 실행하면 끝난 단계와 PySR 실행은 건너뛴다.
- 마지막 업로드가 여섯 번 실패하면 결과를 잃지 않도록 **끄지 않는다**. 시작 전 확인(드라이브, 종료 방법, 테스트)에서 멈춘 경우와 새로 실행한 단계가 없는 경우에도 끄지 않는다.
- 두 번째 실행은 모델 동결을 호스팅에서 자동으로 커밋한다. `git config user.name`과 `user.email`을 미리 설정한다. GitHub에는 올리지 않는다. 커밋이 담긴 `work/hosting/repository.bundle`을 드라이브에서 받아 `git pull repository.bundle HEAD`로 가져온다.
- `shutdown`으로 끄지 못하거나 꺼도 요금이 계속 나오는 호스팅에서는 그 업체의 종료 명령을 `STOP_CMD="..."`로 앞에 붙인다. 컨테이너에서는 이 값이 없으면 시작하지 않는다. 끄지 않으려면 `STOP_CMD=true`로 실행한다.
- `SR_JOBS`(기본 4)는 동시에 돌릴 PySR 수다. 하나당 메모리를 약 1.5GB 쓴다. `JOBS`(기본 4)는 탐색 스레드 수다.
- 예산 실험은 예행연습 환경의 속도로 코어 하나에 2~10시간이다. 3,000,000단위 실행 하나는 약 30~40분이고, 그 도중에 끊기면 그 실행만 처음부터 다시 한다.
- 단계를 직접 실행할 때는 아래 명령의 `.venv\Scripts\python`을 `.venv/bin/python`으로 바꿔 쓴다.
- 이 코드는 아직 Windows에서만 실행해 봤다. 스크립트가 시작할 때 테스트와 `verify`를 먼저 돌린다.

#### Runpod

| 항목 | 값 |
|---|---|
| 서버 | CPU Pod, 16 vCPU, 메모리 64GB (3 GHz General Purpose) |
| 이미지 | `runpod/base:3.1.1-ubuntu2404`. Python 3.12가 들어 있다 |
| 저장 공간 | 네트워크 볼륨 20GB를 `/workspace`에 연결. **CPU Pod는 네트워크 볼륨이 없으면 끌 때 모든 파일이 지워진다** |
| 실행 | `SR_JOBS=10 JOBS=16 nohup bash run_hosting.sh > /dev/null 2>&1 &` |

- 저장소는 `/workspace` 안에 받는다. `rclone config` 전에 `export RCLONE_CONFIG=/workspace/rclone.conf`를 실행해 드라이브 연결도 그 안에 저장한다.
- `rclone` 실행 파일은 `/workspace` 밖에 설치되므로, 서버를 다시 켜면 한 번 더 설치한다.
- 종료 명령은 스크립트가 `runpodctl pod stop`으로 정한다. 끈 뒤에도 네트워크 볼륨 요금은 볼륨을 지울 때까지 나온다.

## 실행 순서

모든 명령은 `.venv\Scripts\python -m heurishift2 <단계>`로 실행한다. 순서는 계획서 9절과 같다.

| 계획서 순서 | 단계 | 하는 일 | 시작 조건 |
|---:|---|---|---|
| 1 | `verify` | 학습 자료 152,756행과 예행연습 1,485행 재현 | - |
| 2 | `budget` | SR 예산 실험, 최종 `max_evals` 결정 | - |
| 3 | `dryrun` | 1편 자료로 아래 단계를 모두 시험 실행 | - |
| 4 | (직접) | 계획서에 `max_evals`를 적고 상태를 ‘동결’로 바꿔 커밋 | - |
| 5 | `generate` | 신규 문제 13,000개 생성 | 계획 동결 커밋 |
| 6 | `train` | 선형식 50개, SR 20회 학습과 후보 정리 | 계획 동결 커밋 |
| 7 | `select` | 주 비교와 필수 분석에 쓸 수식과 w 선택 | 6번 결과 |
| 8 | `quality` | 품질 확인, 필요하면 w를 0.05씩 낮춤 | 7번 결과 |
| 9 | `freeze` | 수식, w, 코드·자료 해시를 `model.json`에 기록. 커밋해야 다음으로 간다(`run_hosting.sh`는 자동 커밋) | 8번 결과 |
| 10 | `final` | 최종 8,000문제 평가와 RQ1 판정 | 모델 동결 커밋 |
| 11 | `analyses`, `timing` | 6절의 필수 보조 분석과 실행 시간 | 10번 결과 |

- 이미 있는 결과는 덮어쓰지 않는다. `final`은 `verdict.json`이 있으면 멈춘다.
- `final`은 `model.json`이 커밋되지 않았거나, 동결 뒤 코드나 문제 파일이 바뀌면 멈춘다.
- `budget`과 `train`은 중간에 멈춰도 다시 실행하면 끝난 PySR 실행을 건너뛴다. `--sr-jobs 2`처럼 늘리면 빨라지지만 프로세스마다 메모리를 약 1.5GB 쓴다.
- 6절의 선택 항목(입력 정보, 학습 방식, 자료, 증류)은 구현하지 않았다.

## 동결 전에 계획서에서 정할 점

코드를 만들면서 계획서의 문구가 자료와 다르거나 비어 있는 곳을 찾았다. 빈 곳은 아래 방식으로 구현했다. 동결 전에 그대로 둘지 정하고 계획서에 적어야 한다.

| 절 | 계획서 | 확인한 사실 또는 구현한 방식 |
|---|---|---|
| 3 | 학습 성분은 ‘최대 최단거리가 2 이상인 698성분’ | **698성분은 1 이상일 때의 수다.** 2 이상은 542성분이다. 698성분과 152,756행은 예행연습의 선형식 손실 50개를 모두 재현하므로, 숫자는 맞고 문구가 틀렸다. 신규 분할에는 계획서대로 2 이상을 적용했다 |
| 3 | 학습 상태 추출은 `default_rng(3)` | 상태가 256개 이하인 성분도 난수를 소모한다. 이렇게 해야 예행연습과 같은 표본이 나온다 |
| 4 | 중복을 버릴 때 비교하는 ‘앞선 후보’ | 이미 남긴 후보와만 비교한다 |
| 4 | Julia 1.13.5는 예행연습 환경 | 코드를 만든 Windows PC에는 1.11.9가 설치됐다. 아래 ‘재현성’ 참고 |
| 2, 4 | SR 예산은 손실의 수렴으로 정한다 | 1편의 1,356문제로 가상 실행하면 RQ1의 답은 10만 단위(SR 시드 10개)와 30만 단위(5개)에서 모두 92% 이상 ‘아니요’다. 그러나 R의 중앙값은 1.03과 1.17로 다르다. 2절 3단계의 세부 결론에는 사용한 예산을 함께 적어야 한다 |
| 5 | w가 달라도 확장 수가 같은 경우 | 더 작은 w를 고른다 |
| 5 | 수식 값이 무한대나 NaN인 경우 | 탐색을 중단하고 끝나지 않은 탐색으로 센다. 6절에 따라 주 비교에서는 RQ1 유보 사유가 된다 |
| 5 | H2·H4의 w | 0.01 간격 재탐색과 품질 확인까지 똑같이 적용한다 |
| 6 | SR 시드 변동의 후보 | 시드 하나의 파레토 목록에 4절 1~3번을 다시 적용한다 |
| 6 | 성분·시드 재표집의 난수 | `default_rng(9100006)`, 20,000회 |
| 6 | 실행 시간 측정 횟수와 순서 | `Random(9100007)`, 5회 반복, 단일 스레드 |

### 재현성

- 예행연습 탐색표 1,485행 중 1,479행이 실패 수와 확장 수 평균이 모두 같다. 나머지 6행은 모두 `logabs1`이 든 수식이며 실패 수는 같고 기하평균은 0.03% 이내로 다르다. 실수 h에서는 마지막 자릿수가 동점 순서를 바꿀 수 있다. 환경 차이로 추정하지만 원인을 확정하지는 못했다.
- PySR은 같은 설정과 시드라도 환경이 다르면 다른 수식을 찾을 수 있다. 기록된 실행 6개를 코드를 만든 PC에서 다시 돌렸을 때 1개만 같은 수식이 나왔다. 같은 PC에서 두 번 돌린 실행 2개는 결과 파일이 완전히 같았다. 예산 실험부터 최종 평가까지 같은 호스팅 환경에서 실행하고, 실제 버전을 계획서에 적는 것이 좋다. 버전은 `training.json`에도 남는다.

## 결과 파일

본실험은 `results/plan2/main/`, 시험 실행은 `results/plan2/dryrun/`에 저장한다. `results/plan2/dryrun_small/`은 코드 점검용으로 SR 시드 2개, 3,000단위만 쓴 시험 실행이며 결과 해석에 쓰지 않는다. 다시 만들 수 있는 중간 파일은 `work/`에 두고 커밋하지 않는다.

| 파일 | 내용 |
|---|---|
| `problems_*.csv`, `generation.json` | 분할별 문제, 제외한 중복, 파일 해시 |
| `candidates.csv`, `groups.json`, `training.json` | 수식 후보, 선택별 후보 목록, PySR 실행별 실제 평가량과 버전 |
| `w_curve.csv`, `selected.json`, `loss_vs_search.csv` | 후보 × w 전체 결과, 고른 수식, 손실과 확장 수의 순위상관 |
| `quality.json`, `model.json` | 품질 확인 이력, 동결한 수식과 w |
| `final_runs.csv`, `final_summary.csv`, `verdict.json` | 문제별 결과, 첫 번째 결과표, RQ1 판정 |
| `analyses.csv`, `sr_seeds.json`, `timing.csv` | 필수 보조 분석, SR 시드 변동, 실행 시간 |

## 코드

| 파일 | 역할 |
|---|---|
| [config.py](heurishift2/config.py) | 계획서가 정한 모든 숫자 |
| [kernel.py](heurishift2/kernel.py) | 모든 방법이 함께 쓰는 A*, 특징, H2·H4, BFS (Numba) |
| [formula.py](heurishift2/formula.py) · [linear.py](heurishift2/linear.py) · [sr.py](heurishift2/sr.py) | 수식 해석과 복잡도, 선형식, PySR과 후보 정리 |
| [data.py](heurishift2/data.py) · [puzzle.py](heurishift2/puzzle.py) | 학습 자료와 문제 생성. `puzzle.py`는 1편과 같은 파일 |
| [selection.py](heurishift2/selection.py) · [verdict.py](heurishift2/verdict.py) | 5절의 선택 규칙, 2절의 판정 |
| [freeze.py](heurishift2/freeze.py) · [stages.py](heurishift2/stages.py) | 동결 검사, 단계별 실행 |

테스트는 `.venv\Scripts\python -m pytest`로 실행한다. 커널은 별도로 짠 순수 Python 구현([reference.py](tests/reference.py))과 확장 수, 경로까지 비교한다.

최종 평가가 끝나면 결과 파일만으로 수식 선택부터 RQ1 판정까지 다시 계산해 볼 수 있다. [audit.py](tests/audit.py)는 순수 Python 탐색과 1편의 H4를 쓰고, 2절과 5절의 규칙을 실험 코드와 별도로 구현했다. 본실험 규모에서는 몇 시간이 걸릴 수 있다.

```powershell
.venv\Scripts\python tests/audit.py results/plan2/main
```
