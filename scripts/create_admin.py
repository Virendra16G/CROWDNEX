"""CLI utility for securely creating or resetting pre-authorized CROWDNEX admin accounts."""
import argparse
import getpass
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.auth import AuthService
from src.database.db import DatabaseManager


def main() -> int:
    parser = argparse.ArgumentParser(description="CROWDNEX Admin Account Provisioning CLI (Login-only system)")
    parser.add_argument("--username", required=True, help="Admin username (min 3 chars)")
    parser.add_argument("--email", help="Admin email (required when creating a new user)")
    parser.add_argument("--password", help="Admin password (omit to enter securely via prompt)")
    parser.add_argument("--reset-password", action="store_true", help="Reset password for an existing admin")
    parser.add_argument("--db-path", default=None, help="Optional SQLite database path")
    args = parser.parse_args()

    password = args.password or os.environ.get("CROWDNEX_ADMIN_PASSWORD")
    if not password:
        password = getpass.getpass("Enter admin password (min 8 chars): ")
        confirm = getpass.getpass("Confirm admin password: ")
        if password != confirm:
            print("Error: Passwords do not match.", file=sys.stderr)
            return 1

    db = DatabaseManager(db_path=args.db_path)
    auth = AuthService(db=db)

    try:
        if args.reset_password:
            ok = auth.reset_admin_password(args.username, password)
            if not ok:
                print(f"Error: Admin '{args.username}' not found.", file=sys.stderr)
                return 1
            print(f"Password updated for admin '{args.username}'.")
            return 0

        if not args.email:
            print("Error: --email is required when creating a new admin account.", file=sys.stderr)
            return 1
        user = auth.create_admin_user(username=args.username, email=args.email, password=password)
        print(f"Created admin account: {user['username']} ({user['email']}) [role={user['role']}]")
        return 0
    except ValueError as ve:
        print(f"Error: {ve}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
