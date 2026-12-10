"""Shared authentication, bcrypt password hashing, brute-force protection, and session/CSRF manager."""
from datetime import datetime
import hmac
import os
import secrets
import time
from typing import Any, Dict, Optional

import bcrypt
from dotenv import load_dotenv

load_dotenv()

SESSION_COOKIE_NAME = "crowdnex_session"
CSRF_COOKIE_NAME = "crowdnex_csrf"
DEFAULT_SESSION_TTL_SECONDS = 12 * 3600       # 12 hours
REMEMBER_ME_TTL_SECONDS = 7 * 24 * 3600       # 7 days
MAX_FAILED_ATTEMPTS = 5
ATTEMPT_WINDOW_SECONDS = 15 * 60              # 15 minutes
LOCKOUT_SECONDS = 5 * 60                      # 5 minutes

# Pre-computed dummy hash used when user does not exist to equalize verification timing
_DUMMY_HASH = bcrypt.hashpw(b"crowdnex-timing-guard-placeholder", bcrypt.gensalt(rounds=10)).decode("utf-8")


class AuthError(Exception):
    """Raised on invalid credentials or inactive account."""


class RateLimitError(Exception):
    """Raised when brute-force lockout is active."""

    def __init__(self, message: str, retry_after: int = LOCKOUT_SECONDS):
        super().__init__(message)
        self.retry_after = max(1, int(retry_after))


def get_auth_secret() -> str:
    """Returns configured secret from environment or generates an ephemeral runtime secret."""
    secret = os.environ.get("CROWDNEX_AUTH_SECRET", "").strip()
    if not secret:
        secret = secrets.token_hex(32)
        os.environ["CROWDNEX_AUTH_SECRET"] = secret
    return secret


def hash_password(plain_password: str) -> str:
    if not plain_password or len(plain_password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    hashed = bcrypt.hashpw(plain_password.encode("utf-8"), bcrypt.gensalt(rounds=12))
    return hashed.decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    if not plain_password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


class AuthService:
    """Authoritative SQLite-backed authentication and session service."""

    def __init__(
        self,
        db: Any,
        max_attempts: int = MAX_FAILED_ATTEMPTS,
        lockout_seconds: int = LOCKOUT_SECONDS,
        default_ttl: int = DEFAULT_SESSION_TTL_SECONDS,
        remember_ttl: int = REMEMBER_ME_TTL_SECONDS,
    ):
        self.db = db
        self.max_attempts = max(1, int(max_attempts))
        self.lockout_seconds = max(1, int(lockout_seconds))
        self.default_ttl = max(1, int(default_ttl))
        self.remember_ttl = max(1, int(remember_ttl))

    def has_any_admin(self) -> bool:
        with self.db.get_connection() as conn:
            row = conn.cursor().execute(
                "SELECT 1 FROM admin_users WHERE is_active = 1 LIMIT 1;"
            ).fetchone()
            return row is not None

    def create_admin_user(
        self,
        username: str,
        email: str,
        password: str,
        role: str = "admin",
    ) -> Dict[str, Any]:
        clean_user = str(username or "").strip()
        clean_email = str(email or "").strip().lower()
        if not clean_user or len(clean_user) < 3:
            raise ValueError("Username must be at least 3 characters.")
        if not clean_email or "@" not in clean_email:
            raise ValueError("A valid email address is required.")
        pw_hash = hash_password(password)
        now_iso = datetime.now().isoformat(timespec="seconds")

        with self.db.get_connection() as conn:
            cur = conn.cursor()
            existing = cur.execute(
                "SELECT id FROM admin_users WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?);",
                (clean_user, clean_email),
            ).fetchone()
            if existing:
                raise ValueError("An admin account with that username or email already exists.")
            cur.execute(
                """
                INSERT INTO admin_users (
                    username, email, password_hash, role, is_active,
                    failed_attempts, locked_until, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 1, 0, 0.0, ?, ?);
                """,
                (clean_user, clean_email, pw_hash, str(role or "admin"), now_iso, now_iso),
            )
            conn.commit()
            uid = cur.lastrowid
            return {
                "id": uid,
                "username": clean_user,
                "email": clean_email,
                "role": str(role or "admin"),
                "is_active": True,
                "created_at": now_iso,
            }

    def reset_admin_password(self, identifier: str, new_password: str) -> bool:
        ident = str(identifier or "").strip()
        pw_hash = hash_password(new_password)
        now_iso = datetime.now().isoformat(timespec="seconds")
        with self.db.get_connection() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                UPDATE admin_users
                SET password_hash = ?, failed_attempts = 0, locked_until = 0.0, updated_at = ?
                WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?);
                """,
                (pw_hash, now_iso, ident, ident),
            )
            conn.commit()
            return cur.rowcount > 0

    def _check_rate_limit(self, conn: Any, key: str, now_ts: float) -> None:
        row = conn.cursor().execute(
            "SELECT attempts, window_start, locked_until FROM auth_rate_limits WHERE rate_key = ?;",
            (key,),
        ).fetchone()
        if row and float(row["locked_until"] or 0.0) > now_ts:
            rem = int(float(row["locked_until"]) - now_ts) + 1
            raise RateLimitError(
                f"Too many failed login attempts. Try again in {rem} seconds.",
                retry_after=rem,
            )

    def _record_rate_failure(self, conn: Any, key: str, now_ts: float) -> Optional[int]:
        cur = conn.cursor()
        row = cur.execute(
            "SELECT attempts, window_start, locked_until FROM auth_rate_limits WHERE rate_key = ?;",
            (key,),
        ).fetchone()
        if not row or (now_ts - float(row["window_start"] or 0.0)) > ATTEMPT_WINDOW_SECONDS:
            attempts = 1
            window_start = now_ts
        else:
            attempts = int(row["attempts"] or 0) + 1
            window_start = float(row["window_start"])

        locked_until = 0.0
        if attempts >= self.max_attempts:
            locked_until = now_ts + self.lockout_seconds

        cur.execute(
            """
            INSERT INTO auth_rate_limits (rate_key, attempts, window_start, locked_until)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(rate_key) DO UPDATE SET
                attempts = excluded.attempts,
                window_start = excluded.window_start,
                locked_until = excluded.locked_until;
            """,
            (key, attempts, window_start, locked_until),
        )
        return int(self.lockout_seconds) if locked_until > now_ts else None

    def _clear_rate_limit(self, conn: Any, key: str) -> None:
        conn.cursor().execute("DELETE FROM auth_rate_limits WHERE rate_key = ?;", (key,))

    def authenticate_and_create_session(
        self,
        identifier: str,
        password: str,
        remember_me: bool = False,
        ip_address: str = "",
        user_agent: str = "",
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        ident = str(identifier or "").strip()
        pw = str(password or "")
        if not ident or not pw:
            raise AuthError("Username/email and password are required.")

        now_ts = float(now) if now is not None else time.time()
        ip_key = f"ip:{str(ip_address or 'unknown').strip()}"
        acct_key = f"acct:{ident.lower()}"

        with self.db.get_connection() as conn:
            self._check_rate_limit(conn, ip_key, now_ts)
            self._check_rate_limit(conn, acct_key, now_ts)

            cur = conn.cursor()
            user_row = cur.execute(
                """
                SELECT id, username, email, password_hash, role, is_active, failed_attempts, locked_until
                FROM admin_users
                WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?)
                LIMIT 1;
                """,
                (ident, ident),
            ).fetchone()

            if user_row and float(user_row["locked_until"] or 0.0) > now_ts:
                rem = int(float(user_row["locked_until"]) - now_ts) + 1
                raise RateLimitError(
                    f"Account temporarily locked due to failed attempts. Try again in {rem} seconds.",
                    retry_after=rem,
                )

            if not user_row or not int(user_row["is_active"] or 0):
                # Equalize timing even for non-existent accounts
                verify_password(pw, _DUMMY_HASH)
                lock1 = self._record_rate_failure(conn, ip_key, now_ts)
                lock2 = self._record_rate_failure(conn, acct_key, now_ts)
                conn.commit()
                if lock1 or lock2:
                    raise RateLimitError(
                        f"Too many failed login attempts. Try again in {self.lockout_seconds} seconds.",
                        retry_after=self.lockout_seconds,
                    )
                raise AuthError("Invalid username/email or password.")

            if not verify_password(pw, user_row["password_hash"]):
                new_fails = int(user_row["failed_attempts"] or 0) + 1
                user_lock = now_ts + self.lockout_seconds if new_fails >= self.max_attempts else 0.0
                cur.execute(
                    "UPDATE admin_users SET failed_attempts = ?, locked_until = ? WHERE id = ?;",
                    (new_fails, user_lock, user_row["id"]),
                )
                lock1 = self._record_rate_failure(conn, ip_key, now_ts)
                lock2 = self._record_rate_failure(conn, acct_key, now_ts)
                conn.commit()
                if user_lock > now_ts or lock1 or lock2:
                    raise RateLimitError(
                        f"Too many failed login attempts. Account locked for {self.lockout_seconds} seconds.",
                        retry_after=self.lockout_seconds,
                    )
                raise AuthError("Invalid username/email or password.")

            # Valid credentials -> clear failure counters and issue brand-new session ID (anti-fixation)
            now_iso = datetime.now().isoformat(timespec="seconds")
            cur.execute(
                "UPDATE admin_users SET failed_attempts = 0, locked_until = 0.0, last_login_at = ?, updated_at = ? WHERE id = ?;",
                (now_iso, now_iso, user_row["id"]),
            )
            self._clear_rate_limit(conn, ip_key)
            self._clear_rate_limit(conn, acct_key)

            session_id = secrets.token_urlsafe(32)
            csrf_token = secrets.token_urlsafe(24)
            ttl = self.remember_ttl if remember_me else self.default_ttl
            expires_at = now_ts + ttl

            cur.execute(
                """
                INSERT INTO auth_sessions (
                    session_id, user_id, csrf_token, remember_me,
                    ip_address, user_agent, created_at, expires_at, revoked
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0);
                """,
                (
                    session_id,
                    user_row["id"],
                    csrf_token,
                    1 if remember_me else 0,
                    str(ip_address or "")[:64],
                    str(user_agent or "")[:200],
                    now_iso,
                    expires_at,
                ),
            )
            conn.commit()

            return {
                "session_id": session_id,
                "csrf_token": csrf_token,
                "expires_at": expires_at,
                "ttl": ttl,
                "remember_me": bool(remember_me),
                "user": {
                    "id": user_row["id"],
                    "username": user_row["username"],
                    "email": user_row["email"],
                    "role": user_row["role"],
                },
            }

    def validate_session(self, session_id: Optional[str], now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        sid = str(session_id or "").strip()
        if not sid:
            return None
        now_ts = float(now) if now is not None else time.time()
        with self.db.get_connection() as conn:
            row = conn.cursor().execute(
                """
                SELECT s.session_id, s.user_id, s.csrf_token, s.remember_me, s.expires_at, s.revoked,
                       u.username, u.email, u.role, u.is_active
                FROM auth_sessions s
                JOIN admin_users u ON u.id = s.user_id
                WHERE s.session_id = ?
                LIMIT 1;
                """,
                (sid,),
            ).fetchone()
            if not row:
                return None
            if int(row["revoked"] or 0) != 0 or int(row["is_active"] or 0) != 1:
                return None
            if float(row["expires_at"] or 0.0) <= now_ts:
                return None
            return {
                "session_id": row["session_id"],
                "user_id": row["user_id"],
                "csrf_token": row["csrf_token"],
                "remember_me": bool(row["remember_me"]),
                "expires_at": float(row["expires_at"]),
                "user": {
                    "id": row["user_id"],
                    "username": row["username"],
                    "email": row["email"],
                    "role": row["role"],
                },
            }

    def revoke_session(self, session_id: Optional[str]) -> None:
        sid = str(session_id or "").strip()
        if not sid:
            return
        with self.db.get_connection() as conn:
            conn.cursor().execute(
                "UPDATE auth_sessions SET revoked = 1 WHERE session_id = ?;",
                (sid,),
            )
            conn.commit()

    @staticmethod
    def verify_csrf(session_data: Dict[str, Any], presented_token: Optional[str]) -> bool:
        expected = str((session_data or {}).get("csrf_token") or "")
        actual = str(presented_token or "")
        if not expected or not actual:
            return False
        return hmac.compare_digest(expected, actual)
