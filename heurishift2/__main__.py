"""python -m heurishift2 <단계>. README.md에 실행 순서가 있다."""
import argparse
from pathlib import Path

from . import stages
from .stages import Profile

STAGES = dict(generate=stages.generate, train=stages.train, select=stages.select,
              quality=stages.quality, freeze=stages.freeze_model, final=stages.final,
              analyses=stages.analyses, timing=stages.timing)


def main():
    parser = argparse.ArgumentParser(prog="heurishift2", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in dict(
            dataset="학습 퍼즐 4,000개 생성 (계획 동결 전)",
            verify="학습 자료와 예행연습 표 재현", budget="SR 예산 실험 (계획 동결 전)",
            generate="신규 문제 생성 (계획 동결 후)", train="선형식 50개와 SR 후보 학습",
            select="수식과 w 선택", quality="품질 확인", freeze="모델 동결 파일 작성",
            final="최종 평가와 RQ1 판정 (한 번만)", analyses="필수 보조 분석",
            timing="실행 시간 측정", dryrun="1편 자료로 전체 절차 시험 실행").items():
        p = sub.add_parser(name, help=text)
        if name != "budget":
            p.add_argument("--jobs", type=int, default=4, help="탐색 스레드 수")
        if name in ("budget", "train", "dryrun"):
            p.add_argument("--sr-jobs", type=int, default=1,
                           help="PySR 프로세스 수. 하나당 메모리 약 1.5GB를 쓴다")
        if name == "dryrun":
            p.add_argument("--max-evals", type=int, default=3000)
            p.add_argument("--seeds", type=int, default=2, help="λ마다 쓸 SR 시드 수")
            p.add_argument("--name", default="dryrun", help="결과 폴더 이름")
    p = sub.add_parser("_worker")
    p.add_argument("base", type=Path)
    p.add_argument("tasks", nargs="+")
    args = parser.parse_args()
    if args.command == "_worker":
        from .sr import worker
        worker(args.base, [tuple(map(int, t.split("/"))) for t in args.tasks])
    elif args.command == "dataset":
        stages.dataset(args.jobs)
    elif args.command == "verify":
        from .verify import verify
        verify(args.jobs)
    elif args.command == "budget":
        stages.budget(args.sr_jobs)
    elif args.command == "dryrun":
        if args.name == "main":
            parser.error("'main'은 본실험 폴더입니다")
        profile = Profile(args.name, tuple(range(201, 201+args.seeds)), args.max_evals, args.jobs,
                          args.sr_jobs)
        for name, stage in STAGES.items():
            print(f"[{name}]", flush=True)
            stage(profile, 100) if name == "timing" else stage(profile)
    else:
        STAGES[args.command](Profile(jobs=args.jobs, sr_jobs=getattr(args, "sr_jobs", 1)))


if __name__ == "__main__":
    main()
