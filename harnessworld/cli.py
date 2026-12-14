import argparse

from harnessworld.db import Base, init_db


def main() -> None:
    parser = argparse.ArgumentParser(prog="harnessworld")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("init-db")
    args = parser.parse_args()

    if args.command == "init-db":
        init_db()
        print("\n".join(sorted(Base.metadata.tables)))


if __name__ == "__main__":
    main()
