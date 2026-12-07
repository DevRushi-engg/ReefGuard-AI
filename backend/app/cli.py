"""CLI utilities for ReefGuard AI backend administration."""
from __future__ import annotations

import argparse
import sys

from app.config import get_settings
from app.db import configure_db, get_session_factory
from app.exceptions import AppError
from app.services.auth import ensure_initial_admin


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    boot = sub.add_parser(
        "bootstrap-admin",
        help="Create or activate the initial administrator account and claim pre-auth records.",
    )
    boot.add_argument("--email", required=True, help="Administrator email address.")
    boot.add_argument("--password", required=True, help="Administrator password (8-128 chars).")
    boot.add_argument(
        "--full-name",
        default="Initial Administrator",
        help="Display name for the administrator account.",
    )

    args = parser.parse_args(argv)
    if args.command == "bootstrap-admin":
        settings = get_settings()
        configure_db(settings.database_url)
        with get_session_factory()() as db:
            try:
                admin = ensure_initial_admin(
                    db,
                    email=args.email,
                    password=args.password,
                    full_name=args.full_name,
                )
            except AppError as exc:
                print(f"Error [{exc.code}]: {exc.message}", file=sys.stderr)
                return 2
        if admin is None:
            print("Error: email and password are required.", file=sys.stderr)
            return 2
        print(f"Administrator ready: id={admin.id} email={admin.email} role={admin.role}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
