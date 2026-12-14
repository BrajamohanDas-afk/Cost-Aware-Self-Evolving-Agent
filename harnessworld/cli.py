import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="harnessworld")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("init-db")
    subparsers.add_parser("fetch-data")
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


if __name__ == "__main__":
    main()
