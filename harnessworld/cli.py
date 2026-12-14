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



if __name__ == "__main__":
    main()
