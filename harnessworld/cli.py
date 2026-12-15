import argparse


def main() -> None:
    from harnessworld.config import settings

    parser = argparse.ArgumentParser(prog="harnessworld")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("init-db")
    subparsers.add_parser("fetch-data")
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--rounds", type=int, default=settings.rounds)
    run_parser.add_argument("--k", type=int, default=settings.k)
    run_parser.add_argument("--depth", type=int, default=settings.depth)
    run_parser.add_argument("--budget", type=float, default=settings.budget_usd)
    run_parser.add_argument("--dry-run", action="store_true")
    report_parser = subparsers.add_parser("report")
    report_parser.add_argument("--run", type=int, required=True)
    report_parser.add_argument("--out", default="runs/report.md")
    args = parser.parse_args()

    if args.command == "init-db":
        from harnessworld.db import Base, init_db

        init_db()
        print("\n".join(sorted(Base.metadata.tables)))
    elif args.command == "fetch-data":
        from harnessworld import benchmarks

        counts = benchmarks.fetch_data()
        splits = benchmarks.load_splits()
        held_in, held_out = splits["held_in"], splits["held_out"]
        print(
            " | ".join(
                f"{name} {counts[name]} held_in={len(held_in[name])} held_out={len(held_out[name])}"
                for name in ("humaneval", "spider")
            )
            + f" | split_hash={benchmarks.split_hash(splits)}"
        )
    elif args.command == "run":
        from harnessworld import benchmarks, evolve
        from harnessworld.db import Run, SessionLocal

        if args.dry_run:
            settings.dry_run = True
        with SessionLocal() as session:
            run = Run(
                status="running",
                stage="queued",
                config_json={
                    "k": args.k,
                    "depth": args.depth,
                    "dry_run": args.dry_run,
                    "seed": benchmarks.SPLIT_SEED,
                },
                rounds=args.rounds,
                budget_usd=args.budget,
                spent_usd=0.0,
            )
            session.add(run)
            session.commit()
            run_id = run.id
            evolve.run_evolution(session, run_id)
            session.refresh(run)
            print(
                f"run={run_id} status={run.status} q_in={run.q_in_final} "
                f"q_out={run.q_out_final} spent=${run.spent_usd:.6f}"
            )
            if run.error:
                print(f"error: {run.error}")
            if run.status != "done":
                raise SystemExit(1)
    elif args.command == "report":
        from harnessworld import report
        from harnessworld.db import SessionLocal

        with SessionLocal() as session:
            print(report.write(session, args.run, args.out))


if __name__ == "__main__":
    main()
