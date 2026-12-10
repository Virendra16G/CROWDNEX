import subprocess
import sys
import time
import pytest
from fastapi.testclient import TestClient

import backend.main as main_mod
from core.auth import (
    AuthError,
    AuthService,
    CSRF_COOKIE_NAME,
    RateLimitError,
    SESSION_COOKIE_NAME,
    hash_password,
    verify_password,
)
from src.database.db import DatabaseManager


def _create_isolated_admin(username="sec_admin", email="sec_admin@crowdnex.test", password="Strong!Password#2026"):
    try:
        main_mod.auth_service.create_admin_user(username=username, email=email, password=password)
    except ValueError:
        main_mod.auth_service.reset_admin_password(username, password)
    return username, email, password


def test_bcrypt_salted_hashing_and_no_signup_surface():
    h1 = hash_password("MySecurePass!123")
    h2 = hash_password("MySecurePass!123")
    assert h1 != h2  # unique random salt per hash
    assert verify_password("MySecurePass!123", h1) is True
    assert verify_password("WrongPassword", h1) is False

    client = TestClient(main_mod.app)
    r_login = client.get("/login")
    assert r_login.status_code == 200
    html_lower = r_login.text.lower()
    assert "sign up" not in html_lower
    assert "create account" not in html_lower
    assert "register" not in html_lower

    # No public registration endpoint
    assert client.post("/api/auth/register", json={"username": "x", "password": "y"}).status_code in (401, 404)


def test_cli_create_admin_script(tmp_path):
    db_file = str(tmp_path / "cli_admin.db")
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/create_admin.py",
            "--db-path", db_file,
            "--username", "cli_master",
            "--email", "cli_master@crowdnex.test",
            "--password", "CliMaster!2026",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    db = DatabaseManager(db_path=db_file)
    auth = AuthService(db=db)
    sess = auth.authenticate_and_create_session("cli_master", "CliMaster!2026")
    assert sess["user"]["username"] == "cli_master"


def test_unauthenticated_dashboard_and_api_protection():
    client = TestClient(main_mod.app)

    # Direct access to dashboard without login redirects to /login
    r_root = client.get("/", follow_redirects=False)
    assert r_root.status_code == 302
    assert r_root.headers["location"] == "/login"

    # Protected APIs return 401
    for method, path in [
        ("GET", "/api/settings"),
        ("GET", "/api/guards/list"),
        ("GET", "/api/guards/deployment_config"),
        ("POST", "/api/camera/stop"),
    ]:
        r = client.request(method, path)
        assert r.status_code == 401, f"{method} {path} returned {r.status_code}"

    # WebSocket rejects unauthenticated connection
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/live"):
            pass


def test_valid_login_refresh_csrf_expiration_and_logout():
    username, email, password = _create_isolated_admin()
    client = TestClient(main_mod.app)

    # Invalid password
    r_bad = client.post("/api/auth/login", json={"identifier": username, "password": "Wrong!Password1"})
    assert r_bad.status_code == 401
    assert SESSION_COOKIE_NAME not in client.cookies

    # Valid login via email
    r_ok = client.post("/api/auth/login", json={"identifier": email, "password": password, "remember_me": True})
    assert r_ok.status_code == 200
    sid_1 = client.cookies.get(SESSION_COOKIE_NAME)
    csrf_1 = client.cookies.get(CSRF_COOKIE_NAME)
    assert sid_1 and csrf_1

    # Verify HTTPOnly on session cookie in Set-Cookie header
    set_cookie_hdr = "; ".join(r_ok.headers.get_list("set-cookie")).lower()
    assert f"{SESSION_COOKIE_NAME}=" in set_cookie_hdr
    assert "httponly" in set_cookie_hdr

    # Page refresh / direct dashboard access now succeeds
    r_dash = client.get("/")
    assert r_dash.status_code == 200
    assert client.get("/api/auth/me").json()["authenticated"] is True
    assert client.get("/api/settings").status_code == 200

    # CSRF check: POST without X-CSRF-Token is rejected with 403
    r_no_csrf = client.post("/api/settings", json={"total_guards": 12})
    assert r_no_csrf.status_code == 403

    # POST with valid X-CSRF-Token succeeds
    r_with_csrf = client.post("/api/settings", json={"total_guards": 12}, headers={"X-CSRF-Token": csrf_1})
    assert r_with_csrf.status_code == 200

    # Re-login issues a brand new session ID (session fixation protection)
    r_ok2 = client.post("/api/auth/login", json={"identifier": username, "password": password, "remember_me": False})
    assert r_ok2.status_code == 200
    sid_2 = client.cookies.get(SESSION_COOKIE_NAME)
    csrf_2 = client.cookies.get(CSRF_COOKIE_NAME)
    assert sid_2 and sid_2 != sid_1

    # Logout invalidates active session and clears cookies
    r_out = client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf_2})
    assert r_out.status_code == 200

    # Previous session token cannot access protected endpoints
    stale_client = TestClient(main_mod.app)
    stale_client.cookies.set(SESSION_COOKIE_NAME, sid_2)
    assert stale_client.get("/api/settings").status_code == 401
    assert stale_client.get("/", follow_redirects=False).status_code == 302


def test_session_expiration_and_bruteforce_lockout(tmp_path):
    db = DatabaseManager(db_path=str(tmp_path / "auth_sec.db"))
    auth = AuthService(db=db, max_attempts=5, lockout_seconds=60, default_ttl=10)
    auth.create_admin_user("lockadmin", "lock@crowdnex.test", "Correct!Pass#99")

    # Session expiration
    sess = auth.authenticate_and_create_session("lockadmin", "Correct!Pass#99", now=1000.0)
    assert auth.validate_session(sess["session_id"], now=1005.0) is not None
    assert auth.validate_session(sess["session_id"], now=1015.0) is None

    # Brute-force protection: 5 failed attempts trigger RateLimitError
    for i in range(4):
        with pytest.raises(AuthError):
            auth.authenticate_and_create_session("lockadmin", f"BadPass{i}!", ip_address="10.0.0.5", now=2000.0 + i)
    with pytest.raises(RateLimitError):
        auth.authenticate_and_create_session("lockadmin", "BadPass5!", ip_address="10.0.0.5", now=2005.0)

    # Even correct password is blocked during lockout window
    with pytest.raises(RateLimitError):
        auth.authenticate_and_create_session("lockadmin", "Correct!Pass#99", ip_address="10.0.0.5", now=2010.0)


def test_streamlit_login_gate_blocks_unauthenticated_access(tmp_path):
    from streamlit.testing.v1 import AppTest

    db = DatabaseManager(str(tmp_path / "st_auth.db"))
    at = AppTest.from_file("app.py", default_timeout=45)
    at.session_state["db"] = db
    at.run()
    assert not at.exception
    # Sidebar navigation buttons must NOT exist before login
    assert len(at.button) == 0 or all("nav_" not in (b.key or "") for b in at.button)
