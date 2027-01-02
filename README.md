# HeuriShift-II
Investigating the effects of feature representation, data distribution, and loss functions on symbolic regression-based heuristics for Rush Hour.

## 결과

**질문** · 러시아워 퍼즐을 A\*로 풀 때, 기호 회귀(SR)로 찾은 휴리스틱은 최단해 비율 99% 이상을 유지하면서 선형 휴리스틱보다 탐색량을 10% 이상 줄이는가?

**답** · **아니요.** SR휴리스틱의 탐색량은 선형 휴리스틱보다 3.1% 적었지만(95% 신뢰구간 2.8~3.3%), 기준인 10%에는 미치지 못했다.

학습에 쓰지 않은 새 퍼즐 8,000개의 결과다.

| 휴리스틱 | 만든 방법 | 탐색량 | 선형 대비 | 최단해 비율 |
|---|---|---:|---:|---:|
| **SR** (w = 1.01) | 기호 회귀 | 56.1 | −3.1% | 99.39% |
| **선형** (w = 1.01) | 선형 회귀 | 57.9 | 기준 | 99.43% |
| H2 (w = 1) | 사람이 설계 | 67.3 | +16.4% | 100% |
| H4 (w = 0.91) | 사람이 설계 | 50.0 | −13.6% | 99.99% |
| H4 (w = 1) | 사람이 설계 | 18.3 | −68.3% | 99.45% |

- 탐색량은 A\*가 확장한 상태 수의 기하평균이고, 적을수록 좋다. 최단해 비율은 가장 짧은 풀이를 찾은 퍼즐의 비율이다. w는 휴리스틱 값에 곱한 수다.
- 사람이 설계한 휴리스틱과 비교하면 SR휴리스틱은 H2보다 탐색량이 적었지만 H4보다는 많았다.
- SR은 시드에 따라 결과가 크게 달랐다. 시드 10개를 하나씩 따로 쓰면 8개는 선형 휴리스틱보다 탐색량이 6~17% 많았다.
- 입력 정보의 영향은 실험하지 않았고, SR 계산량의 영향은 학습 손실로만 확인했다.

찾은 식은 다음과 같다. x1은 목표 차의 앞을 막는 차의 수, x2는 그 차들을 잇달아 막고 있는 다른 차의 수, x3은 막는 차들을 비키는 데 필요한 최소 이동 거리의 합이다.

```text
SR    ln(1 + max(x2, 1.742)) + min(x3, 1.422·x1)
선형   0.773 + 0.577·x1 + 0.155·x2 + 0.519·x3
```

판정 규칙은 본실험 전에 [사전 연구 계획서](PLAN_HEURISHIFT2.md)로 고정했다. 원본 결과는 [판정](results/plan2/main/verdict.json), [결과표](results/plan2/main/final_summary.csv), [보조 분석](results/plan2/main/analyses.csv)에 있다.

아래는 실험 코드의 실행 방법이다.

## 설치

Python 3.12와 Git이 필요하다. Julia는 PySR을 처음 불러올 때 가상환경 안에 자동으로 설치된다.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m heurishift2 verify
```

`verify`는 1편의 고정 커밋을 `external/`에 내려받고, 학습 퍼즐 4,000개와 예행연습 표를 다시 만들어 기록과 비교한다.

### 리눅스 호스팅

본실험은 호스팅에서 실행한다. 최소 코어 4개, 메모리 8GB와 **꺼도 지워지지 않는 디스크**가 필요하다. GPU는 쓰지 않는다. [run_hosting.sh](run_hosting.sh)가 갈 수 있는 단계까지 실행하고, 결과를 GitHub에 올린 뒤 호스팅을 끈다.

**1. 설치** · [setup_hosting.sh](setup_hosting.sh)가 Python 패키지, rclone, Julia를 저장소 안의 `.venv`에 설치하고 테스트한다. 서버를 껐다 켜도 다시 설치할 필요가 없다. `python3.12`가 있는 x86_64 서버여야 한다.

```bash
bash setup_hosting.sh
```

**2. 결과를 보관할 곳** · 기본은 이 저장소의 `claude/hosting-results` 브랜치다. 지금 커밋에 `results/plan2/`와 `work/`를 얹은 커밋을 올리고, `main`과 코드 브랜치는 건드리지 않는다. 서버가 이 저장소에 쓸 수 있어야 하므로, 서버에서 만든 SSH 키를 저장소의 deploy key로 쓰기 권한과 함께 등록한다.

구글 드라이브를 쓰려면 `.venv/bin/rclone config`로 원격 `gdrive`(종류 `drive`, 권한 `drive.file`)를 만들고 `DRIVE=gdrive:HeuriShift-II`를 앞에 붙여 실행한다. rclone의 공용 `client_id`는 신규 로그인이 막혀 있어 [직접 만든 client_id](https://rclone.org/drive/#making-your-own-client-id)가 필요하다.

**3. 실행**

```bash
nohup bash run_hosting.sh > /dev/null 2>&1 &
tail -f run.log
```

한 번 켤 때 갈 수 있는 곳까지만 간다. 두 번 실행해야 끝난다.

| 실행 | 단계 | 끝난 뒤 할 일 |
|---|---|---|
| 첫 번째 | `dataset`(학습 퍼즐이 없을 때만), `verify`, `budget`, `dryrun` | 계획서에 `max_evals`를 적고 동결 커밋. 호스팅을 켜고 `git pull` 뒤 다시 실행 |
| 두 번째 | `verify`, `generate`부터 `freeze`, 모델 동결 커밋, `final`, `analyses`, `timing` | 결과 확인 |

- 실행 중에는 15분마다, 끝나면 한 번 더 `results/plan2/`와 `work/`를 올리고 `results/plan2/`를 원본과 비교한다. 결과는 `work/hosting/status.txt`에 한 줄로, 전체 로그는 `work/hosting/run.log`에 있다. PC로 가져올 때는 `git fetch` 뒤 `git checkout origin/claude/hosting-results -- results/plan2`를 쓴다.
- 단계가 실패해도 그때까지의 결과와 로그를 올리고 끈다. 다시 실행하면 끝난 단계와 PySR 실행은 건너뛴다.
- 마지막 업로드가 여섯 번 실패하면 결과를 잃지 않도록 **끄지 않는다**. 결과가 네트워크 볼륨에 남는 Runpod에서는 끈다. 시작 전 확인(업로드, 종료 방법, 테스트)에서 멈춘 경우와 새로 실행한 단계가 없는 경우에는 어디서든 끄지 않는다.
- 두 번째 실행은 모델 동결을 호스팅에서 자동으로 커밋한다. `git config user.name`과 `user.email`을 미리 설정한다. 이 커밋은 `claude/hosting-results`의 이력에 함께 올라간다. 같은 커밋이 `work/hosting/repository.bundle`에도 있다.
- `shutdown`으로 끄지 못하거나 꺼도 요금이 계속 나오는 호스팅에서는 그 업체의 종료 명령을 `STOP_CMD="..."`로 앞에 붙인다. 컨테이너에서는 이 값이 없으면 시작하지 않는다. 끄지 않으려면 `STOP_CMD=true`로 실행한다.
- `SR_JOBS`(기본 4)는 동시에 돌릴 PySR 수다. 하나당 메모리를 약 1.5GB 쓴다. `JOBS`(기본 4)는 탐색 스레드 수다.
- 예산 실험은 예행연습 환경의 속도로 코어 하나에 2\~10시간이다. 3,000,000단위 실행 하나는 약 30\~40분이고, 그 도중에 끊기면 그 실행만 처음부터 다시 한다.
- 단계를 직접 실행할 때는 아래 명령의 `.venv\Scripts\python`을 `.venv/bin/python`으로 바꿔 쓴다.
- 코드는 Windows에서 만들었고, 본실험은 Runpod 서버(Ubuntu 20.04)에서 실행했다. 스크립트가 시작할 때 테스트와 `verify`를 먼저 돌린다.

#### Runpod

| 항목 | 값 |
|---|---|
| 서버 | CPU Pod, 5 GHz, 16 vCPU, 메모리 32GB |
| 이미지 | 기본값 `runpod/base:0.7.0-ubuntu2004`. Python 3.12가 들어 있다 |
| 저장 공간 | 컨테이너 디스크 10GB, 네트워크 볼륨 20GB를 `/workspace`에 연결. **CPU Pod는 네트워크 볼륨이 없으면 끌 때 모든 파일이 지워진다** |

서버의 터미널에서 차례로 실행한다. 서버가 결과를 올리려면 쓰기 권한이 필요하므로, `github_key.pub`의 내용을 저장소의 Settings → Deploy keys에 쓰기 권한과 함께 등록한 뒤 `git clone`을 실행한다.

```bash
cd /workspace
ssh-keygen -t ed25519 -N '' -f github_key
cat github_key.pub
git clone -c core.sshCommand='ssh -i /workspace/github_key' -b claude/experiment-code git@github.com:144Dream1ng/HeuriShift-II.git
cd HeuriShift-II
bash setup_hosting.sh
SR_JOBS=10 JOBS=16 nohup bash run_hosting.sh > /dev/null 2>&1 &
tail -f run.log
```

- 종료는 스크립트가 서버 안의 `RUNPOD_API_KEY`로 Runpod API를 불러서 한다. 이미지에 든 `runpodctl`은 1.14라 `pod stop` 명령이 없다. 끈 뒤에도 네트워크 볼륨 요금은 볼륨을 지울 때까지 나온다.

## 실행 순서

모든 명령은 `.venv\Scripts\python -m heurishift2 <단계>`로 실행한다. 순서는 계획서 9절과 같다.

| 계획서 순서 | 단계 | 하는 일 | 시작 조건 |
|---:|---|---|---|
| 1 | `dataset` | 학습 퍼즐 4,000개와 상태 159,631개 생성. 결과가 저장소에 있으므로 다시 할 필요가 없다 | - |
| 1 | `verify` | 학습 자료를 다시 만들어 비교, 예행연습 표 1,485행 재현 | - |
| 2 | `budget` | SR 예산 실험, 최종 `max_evals` 결정 | - |
| 3 | `dryrun` | 1편 자료로 아래 단계를 모두 시험 실행 | - |
| 4 | (직접) | 계획서에 `max_evals`를 적고 상태를 ‘동결’로 바꿔 커밋 | - |
| 5 | `generate` | 평가용 신규 문제 13,000개 생성 | 계획 동결 커밋 |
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

## 계획 동결

바뀐 규칙과 이유는 계획서 10절에 있다. 예산 실험 결과(`max_evals` = 100,000)와 서버의 실제 버전은 4절에 적었다. 계획은 v1.0으로 동결했다(2026-12-28).

### 재현성

- 예행연습 탐색표 1,485행의 실패 수와 확장 수 평균이 서버(Ubuntu 20.04)에서는 모두 같다. 코드를 만든 Windows PC에서는 1,479행이 같다. 나머지 6행은 모두 `logabs1`이 든 수식이며 실패 수는 같고 기하평균은 0.03% 이내로 다르다. 실수 h에서는 마지막 자릿수가 동점 순서를 바꿀 수 있다. 환경 차이로 추정하지만 원인을 확정하지는 못했다.
- PySR은 같은 설정과 시드라도 환경이 다르면 다른 수식을 찾을 수 있다. 기록된 실행 6개를 코드를 만든 PC에서 다시 돌렸을 때 1개만 같은 수식이 나왔다. 같은 PC에서 두 번 돌린 실행 2개는 결과 파일이 완전히 같았다. 예산 실험부터 최종 평가까지 같은 호스팅 환경에서 실행하고, 실제 버전을 계획서에 적는 것이 좋다. 버전은 `training.json`에도 남는다.

## 결과 파일

학습 자료는 `results/plan2/training/`, 본실험은 `results/plan2/main/`, 시험 실행은 `results/plan2/dryrun/`에 저장한다. `results/plan2/dryrun_small/`은 코드 점검용으로 SR 시드 2개, 3,000단위만 쓴 시험 실행이며 결과 해석에 쓰지 않는다. 다시 만들 수 있는 중간 파일은 `work/`에 두고 커밋하지 않는다.

| 파일 | 내용 |
|---|---|
| `training/problems.csv`, `training/rows.npz` | 학습 퍼즐, 뽑은 상태의 특징과 최단거리 |
| `problems_*.csv`, `generation.json` | 분할별 문제, 제외한 중복, 파일 해시 |
| `candidates.csv`, `groups.json`, `training.json` | 수식 후보, 선택별 후보 목록, PySR 실행별 실제 평가량과 버전 |
| `w_curve.csv`, `selected.json`, `loss_vs_search.csv` | 후보 × w 전체 결과, 고른 수식, 손실과 확장 수의 순위상관 |
| `quality.json`, `model.json` | 품질 확인 이력, 동결한 수식과 w |
| `final_runs.csv`, `final_summary.csv`, `verdict.json` | 문제별 결과, 첫 번째 결과표, RQ1 판정 |
| `analyses.csv`, `sr_seeds.json`, `timing.csv` | 필수 보조 분석, SR 시드 변동, 실행 시간 |

`results/plan2/discussion.json`은 논문의 논의에 쓴 숫자다. 최종 결과를 본 뒤에 추가한 탐색적 분석이며 RQ1의 판정에는 쓰지 않았다. [discussion.py](analysis/discussion.py)가 학습 자료와 본실험 결과를 읽어 계산하고, 동결한 실험 코드는 바꾸지 않는다.

```powershell
.venv\Scripts\python analysis/discussion.py
```

## 코드

| 파일 | 역할 |
|---|---|
| [config.py](heurishift2/config.py) | 계획서가 정한 모든 숫자 |
| [kernel.py](heurishift2/kernel.py) | 모든 방법이 함께 쓰는 A*, 특징, H2·H4, BFS (Numba) |
| [formula.py](heurishift2/formula.py) · [linear.py](heurishift2/linear.py) · [sr.py](heurishift2/sr.py) | 수식 해석과 복잡도, 선형식, PySR과 후보 정리 |
| [data.py](heurishift2/data.py) · [puzzle.py](heurishift2/puzzle.py) | 학습 자료와 평가 문제 생성. `puzzle.py`는 1편과 같은 파일 |
| [selection.py](heurishift2/selection.py) · [verdict.py](heurishift2/verdict.py) | 5절의 선택 규칙, 2절의 판정 |
| [freeze.py](heurishift2/freeze.py) · [stages.py](heurishift2/stages.py) | 동결 검사, 단계별 실행 |

테스트는 `.venv\Scripts\python -m pytest`로 실행한다. 커널은 별도로 짠 순수 Python 구현([reference.py](tests/reference.py))과 확장 수, 경로까지 비교한다.

최종 평가가 끝나면 결과 파일만으로 수식 선택부터 RQ1 판정까지 다시 계산해 볼 수 있다. [audit.py](tests/audit.py)는 순수 Python 탐색과 1편의 H4를 쓰고, 2절과 5절의 규칙을 실험 코드와 별도로 구현했다. 본실험 규모에서는 몇 시간이 걸릴 수 있다.

```powershell
.venv\Scripts\python tests/audit.py results/plan2/main
```
