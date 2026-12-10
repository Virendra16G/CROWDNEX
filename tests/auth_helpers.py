"""Test-only helper for authenticating TestClient against real AuthService."""
import backend.main as main_mod
from core.auth import CSRF_COOKIE_NAME


_TEST_USER = "pytest_admin"
_TEST_EMAIL = "pytest_admin@crowdnex.test"
_TEST_PASS = "Pytest!Strong#2026"


def ensure_test_admin() -> None:
    try:
        main_mod.auth_service.create_admin_user(
            username=_TEST_USER,
            email=_TEST_EMAIL,
            password=_TEST_PASS,
            role="admin",
        )
    except ValueError:
        main_mod.auth_service.reset_admin_password(_TEST_USER, _TEST_PASS)


def login_test_client(client):
    ensure_test_admin()
    resp = client.post(
        "/api/auth/login",
        json={"identifier": _TEST_USER, "password": _TEST_PASS, "remember_me": False},
    )
    assert resp.status_code == 200, f"Test login failed: {resp.text}"
    csrf = client.cookies.get(CSRF_COOKIE_NAME, "")
    if csrf:
        client.headers.update({"X-CSRF-Token": csrf})
    return client
