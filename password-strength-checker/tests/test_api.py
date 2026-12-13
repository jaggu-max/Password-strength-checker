"""Phase 2 - Integration testing: Flask routes trigger ML predictions (200 OK)."""
import json
import os
import subprocess
import sys
import unittest
from urllib.parse import parse_qs, urlsplit
from unittest.mock import patch

from authlib.integrations.base_client.errors import OAuthError
from requests.exceptions import RequestException

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import app, BUNDLE, google  # noqa: E402


class TestDeploymentConfiguration(unittest.TestCase):
    def test_vercel_requires_runtime_secrets(self):
        project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = os.environ.copy()
        for key in (
            "FLASK_SECRET_KEY",
            "PASSWORD_CHECKER_SECRET_KEY",
            "PASSWORD_CHECKER_LOGIN_PASSWORD",
            "RENDER",
        ):
            env.pop(key, None)
        env.update({"VERCEL": "1", "PYTHON_DOTENV_DISABLED": "1"})

        missing_session_key = subprocess.run(
            [sys.executable, "-B", "-c", "import app"],
            cwd=project_dir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(missing_session_key.returncode, 0)
        self.assertIn("FLASK_SECRET_KEY must be configured", missing_session_key.stderr)

        env["FLASK_SECRET_KEY"] = "test-only-session-key"
        missing_login_password = subprocess.run(
            [sys.executable, "-B", "-c", "import app"],
            cwd=project_dir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(missing_login_password.returncode, 0)
        self.assertIn(
            "PASSWORD_CHECKER_LOGIN_PASSWORD must be configured",
            missing_login_password.stderr,
        )

    def test_vercel_oauth_environment_is_loaded_and_registered(self):
        project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = os.environ.copy()
        for key in (
            "FLASK_SECRET_KEY",
            "PASSWORD_CHECKER_SECRET_KEY",
            "PASSWORD_CHECKER_LOGIN_PASSWORD",
            "GOOGLE_CLIENT_ID",
            "GOOGLE_CLIENT_SECRET",
            "GOOGLE_REDIRECT_URI",
            "RENDER",
        ):
            env.pop(key, None)
        env.update({
            "VERCEL": "1",
            "PYTHON_DOTENV_DISABLED": "1",
            "FLASK_SECRET_KEY": "test-only-session-key",
            "PASSWORD_CHECKER_LOGIN_PASSWORD": "test-only-login-password",
            "GOOGLE_CLIENT_ID": "test-only-client-id",
            "GOOGLE_CLIENT_SECRET": "test-only-client-secret",
            "GOOGLE_REDIRECT_URI": "https://checker.example/login/google/callback",
        })
        script = (
            "from app import app, google; "
            "print(all((app.secret_key == 'test-only-session-key', "
            "app.config['GOOGLE_REDIRECT_URI'] == "
            "'https://checker.example/login/google/callback', "
            "google.client_id == 'test-only-client-id', "
            "google.client_secret == 'test-only-client-secret')))"
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=project_dir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "True")
        self.assertNotIn("test-only-client-secret", result.stdout + result.stderr)


@unittest.skipIf(BUNDLE is None, "model.pkl missing - run python ml/train_model.py first")
class TestApi(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.login()

    def post(self, payload):
        return self.client.post("/api/check", json=payload)

    def login(self, name="Test User", password="Admin@123"):
        return self.client.post("/login", data={"name": name, "password": password})

    def test_home_page(self):
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_health(self):
        self.assertEqual(self.client.get("/api/health").get_json()["status"], "ok")

    def test_weak(self):
        r = self.post({"password": "password"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["category"], "weak")

    def test_strong(self):
        r = self.post({"password": "xK9#mQ2$vL7@pR4!zT"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["category"], "strong")

    def test_response_shape(self):
        d = self.post({"password": "Hello123!"}).get_json()
        for key in ("category", "confidence", "probabilities", "suggestions", "analysis", "model"):
            self.assertIn(key, d)
        self.assertIn(d["category"], ("weak", "medium", "strong"))
        self.assertTrue(0.0 <= d["confidence"] <= 1.0)

    def test_empty_password_rejected(self):
        self.assertEqual(self.post({"password": ""}).status_code, 400)

    def test_missing_field_rejected(self):
        self.assertEqual(self.post({"pwd": "abc"}).status_code, 400)

    def test_wrong_type_rejected(self):
        self.assertEqual(self.post({"password": 12345}).status_code, 400)

    def test_too_long_rejected(self):
        self.assertEqual(self.post({"password": "a" * 129}).status_code, 400)

    def test_non_json_rejected(self):
        r = self.client.post("/api/check", data="password=abc", content_type="text/plain")
        self.assertEqual(r.status_code, 415)

    def test_get_not_allowed(self):
        self.assertEqual(self.client.get("/api/check").status_code, 405)

    def test_no_store_header(self):
        r = self.post({"password": "abc"})
        self.assertEqual(r.headers.get("Cache-Control"), "no-store")

    def test_password_not_echoed(self):
        secret = "UniqueSecret_#98127"
        r = self.post({"password": secret})
        self.assertNotIn(secret, r.get_data(as_text=True))
        bad = self.post({"password": "x" * 500 + secret})
        self.assertNotIn(secret, bad.get_data(as_text=True))

    def test_model_info(self):
        r = self.client.get("/api/model-info")
        self.assertEqual(r.status_code, 200)
        self.assertIn("best_model", r.get_json())


class TestAuthentication(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_home_shows_login_when_signed_out(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Welcome back", response.data)
        self.assertIn(b"Continue with Google", response.data)

    def test_pwa_manifest_icons_and_root_service_worker(self):
        manifest_response = self.client.get("/static/manifest.webmanifest")
        self.assertEqual(manifest_response.status_code, 200)
        manifest = json.loads(manifest_response.get_data(as_text=True))
        manifest_response.close()
        self.assertEqual(manifest["display"], "standalone")
        for icon in manifest["icons"]:
            icon_response = self.client.get(icon["src"])
            self.assertEqual(icon_response.status_code, 200)
            self.assertEqual(icon_response.mimetype, "image/svg+xml")
            icon_response.close()

        worker_response = self.client.get("/service-worker.js")
        self.assertEqual(worker_response.status_code, 200)
        self.assertEqual(worker_response.headers["Service-Worker-Allowed"], "/")
        self.assertIn(b"/static/offline.html", worker_response.data)
        worker_response.close()

    def test_google_sign_in_requires_credentials(self):
        with patch.dict(app.config, {
            "GOOGLE_CLIENT_ID": None,
            "GOOGLE_CLIENT_SECRET": None,
        }):
            with self.assertLogs(app.logger, level="ERROR") as captured:
                response = self.client.get("/login/google")
        self.assertEqual(response.status_code, 503)
        self.assertIn(b"Google sign-in is not configured", response.data)
        log_output = "\n".join(captured.output)
        self.assertIn("GOOGLE_CLIENT_ID", log_output)
        self.assertIn("GOOGLE_CLIENT_SECRET", log_output)

    def test_google_login_uses_render_backend_callback(self):
        with patch.dict(app.config, {
            "GOOGLE_CLIENT_ID": "test-client-id",
            "GOOGLE_CLIENT_SECRET": "test-client-secret",
            "GOOGLE_REDIRECT_URI": None,
            "RENDER_EXTERNAL_URL": "https://password-strength-checker.onrender.com",
        }):
            with patch.object(
                google,
                "authorize_redirect",
                return_value=app.response_class("", status=302),
            ) as authorize_redirect:
                response = self.client.get("/login/google")

        self.assertEqual(response.status_code, 302)
        authorize_redirect.assert_called_once_with(
            "https://password-strength-checker.onrender.com/login/google/callback"
        )

    def test_google_login_uses_configured_vercel_callback(self):
        callback_uri = "https://password-checker.example/login/google/callback"
        with patch.dict(app.config, {
            "GOOGLE_CLIENT_ID": "test-client-id",
            "GOOGLE_CLIENT_SECRET": "test-client-secret",
            "GOOGLE_REDIRECT_URI": callback_uri,
            "RENDER_EXTERNAL_URL": None,
        }):
            with patch.dict(os.environ, {"VERCEL": "1"}):
                with patch.object(
                    google,
                    "authorize_redirect",
                    return_value=app.response_class("", status=302),
                ) as authorize_redirect:
                    response = self.client.get("/login/google")

        self.assertEqual(response.status_code, 302)
        authorize_redirect.assert_called_once_with(callback_uri)

    def test_google_login_redirects_to_google_authorization_endpoint(self):
        callback_uri = "https://password-checker.example/login/google/callback"
        with patch.dict(app.config, {
            "GOOGLE_CLIENT_ID": "test-client-id",
            "GOOGLE_CLIENT_SECRET": "test-client-secret",
            "GOOGLE_REDIRECT_URI": callback_uri,
        }):
            with patch.dict(os.environ, {"VERCEL": "1"}):
                with patch.object(google, "client_id", "test-client-id"):
                    with patch.object(google, "client_secret", "test-client-secret"):
                        with patch.object(
                            google,
                            "load_server_metadata",
                            return_value={
                                "authorization_endpoint":
                                    "https://accounts.google.com/o/oauth2/v2/auth"
                            },
                        ):
                            response = self.client.get("/login/google")

        self.assertEqual(response.status_code, 302)
        self.assertEqual(
            urlsplit(response.location).netloc,
            "accounts.google.com",
        )
        query = parse_qs(urlsplit(response.location).query)
        self.assertEqual(query["client_id"], ["test-client-id"])
        self.assertEqual(query["redirect_uri"], [callback_uri])

    def test_vercel_google_login_requires_configured_callback(self):
        with patch.dict(app.config, {
            "GOOGLE_CLIENT_ID": "test-client-id",
            "GOOGLE_CLIENT_SECRET": "test-client-secret",
            "GOOGLE_REDIRECT_URI": None,
        }):
            with patch.dict(os.environ, {"VERCEL": "1"}):
                with self.assertLogs(app.logger, level="ERROR") as captured:
                    response = self.client.get("/login/google")

        self.assertEqual(response.status_code, 503)
        self.assertIn(b"redirect URI is not configured", response.data)
        self.assertIn("GOOGLE_REDIRECT_URI", "\n".join(captured.output))

    def test_google_login_uses_local_backend_callback(self):
        with patch.dict(app.config, {
            "GOOGLE_CLIENT_ID": "test-client-id",
            "GOOGLE_CLIENT_SECRET": "test-client-secret",
            "GOOGLE_REDIRECT_URI": None,
            "RENDER_EXTERNAL_URL": None,
            "SESSION_COOKIE_SECURE": False,
        }):
            with patch.object(
                google,
                "authorize_redirect",
                return_value=app.response_class("", status=302),
            ) as authorize_redirect:
                response = self.client.get(
                    "/login/google", base_url="http://127.0.0.1:5000"
                )

        self.assertEqual(response.status_code, 302)
        authorize_redirect.assert_called_once_with(
            "http://127.0.0.1:5000/login/google/callback"
        )

    def test_google_callback_stores_profile_and_redirects_to_dashboard(self):
        userinfo = {
            "sub": "google-user-123",
            "name": "Google User",
            "email": "google@example.com",
            "email_verified": True,
            "picture": "https://example.com/avatar.png",
        }
        with patch.dict(app.config, {
            "GOOGLE_CLIENT_ID": "test-client-id",
            "GOOGLE_CLIENT_SECRET": "test-client-secret",
        }):
            with patch.object(
                google, "authorize_access_token", return_value={"userinfo": userinfo}
            ):
                response = self.client.get("/login/google/callback")

        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.headers["Location"], "/")
        with self.client.session_transaction() as browser_session:
            self.assertEqual(browser_session["user_id"], "google-user-123")
            self.assertEqual(browser_session["user_name"], "Google User")
            self.assertEqual(browser_session["user_email"], "google@example.com")
            self.assertEqual(browser_session["user_picture"], "https://example.com/avatar.png")
            self.assertTrue(browser_session.permanent)

        dashboard = self.client.get("/")
        self.assertIn(b"Google User / WORKSPACE", dashboard.data)
        self.assertIn(b"google@example.com", dashboard.data)

    def test_google_callback_logs_missing_settings_without_values(self):
        with patch.dict(app.config, {
            "GOOGLE_CLIENT_ID": "test-client-id",
            "GOOGLE_CLIENT_SECRET": None,
        }):
            with self.assertLogs(app.logger, level="ERROR") as captured:
                response = self.client.get("/login/google/callback")

        self.assertEqual(response.status_code, 503)
        log_output = "\n".join(captured.output)
        self.assertIn("GOOGLE_CLIENT_SECRET", log_output)
        self.assertNotIn("GOOGLE_CLIENT_ID", log_output)
        self.assertNotIn("client-secret", log_output)

    def test_google_callback_logs_authlib_error_without_details(self):
        with patch.dict(app.config, {
            "GOOGLE_CLIENT_ID": "test-client-id",
            "GOOGLE_CLIENT_SECRET": "test-client-secret",
        }):
            with patch.object(
                google,
                "authorize_access_token",
                side_effect=OAuthError(
                    "invalid_grant",
                    "sensitive provider description",
                ),
            ):
                with self.assertLogs(app.logger, level="WARNING") as captured:
                    response = self.client.get("/login/google/callback")

        self.assertEqual(response.status_code, 400)
        log_output = "\n".join(captured.output)
        self.assertIn("Google OAuth callback failed", log_output)
        self.assertNotIn("sensitive provider description", log_output)
        self.assertNotIn("test-client-secret", log_output)

    def test_google_callback_logs_network_error_without_details(self):
        with patch.dict(app.config, {
            "GOOGLE_CLIENT_ID": "test-client-id",
            "GOOGLE_CLIENT_SECRET": "test-client-secret",
        }):
            with patch.object(
                google,
                "authorize_access_token",
                side_effect=RequestException("sensitive transport details"),
            ):
                with self.assertLogs(app.logger, level="ERROR") as captured:
                    response = self.client.get("/login/google/callback")

        self.assertEqual(response.status_code, 502)
        log_output = "\n".join(captured.output)
        self.assertIn("Google OAuth token or user-info request failed", log_output)
        self.assertNotIn("sensitive transport details", log_output)
        self.assertNotIn("test-client-secret", log_output)

    def test_login_rejects_incorrect_password(self):
        response = self.client.post(
            "/login", data={"name": "Mohan", "password": "incorrect"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Incorrect password", response.data)
        self.assertEqual(self.client.get("/welcome").status_code, 302)

    def test_login_requires_name(self):
        response = self.client.post(
            "/login", data={"name": " ", "password": "Admin@123"}
        )
        self.assertIn(b"Please enter your name", response.data)

    def test_login_welcome_dashboard_and_logout(self):
        response = self.client.post(
            "/login", data={"name": "Mohan", "password": "Admin@123"}
        )
        self.assertEqual(response.status_code, 302)
        welcome = self.client.get("/welcome")
        self.assertIn(b"Welcome, Mohan!", welcome.data)
        dashboard = self.client.get("/")
        self.assertIn(b"Welcome, Mohan / WORKSPACE", dashboard.data)
        self.assertIn(b'id="install-app"', dashboard.data)
        self.assertEqual(self.client.post("/logout").status_code, 302)
        with self.client.session_transaction() as browser_session:
            self.assertNotIn("user_name", browser_session)
        self.assertIn(b"Welcome back", self.client.get("/").data)

    def test_password_api_requires_login(self):
        response = self.client.post("/api/check", json={"password": "abc"})
        self.assertEqual(response.status_code, 401)

    def test_password_checker_api_request_keeps_session_credentials(self):
        script_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "public", "static", "js", "app.js",
        )
        with open(script_path, encoding="utf-8") as script_file:
            script = script_file.read()
        self.assertIn('credentials: "same-origin"', script)
        self.assertNotIn('credentials: "omit"', script)


class TestLegalPages(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_privacy_and_terms_are_public(self):
        for route, heading in (
            ("/privacy", b"Privacy Policy"),
            ("/terms", b"Terms of Service"),
        ):
            with self.subTest(route=route):
                response = self.client.get(route)
                self.assertEqual(response.status_code, 200)
                self.assertIn(heading, response.data)
                self.assertIn(b'name="viewport"', response.data)
                self.assertNotIn(b"login/google", response.data)

    def test_legal_pages_use_configured_contact_email(self):
        with patch.dict(app.config, {"CONTACT_EMAIL": "support@example.com"}):
            for route in ("/privacy", "/terms"):
                with self.subTest(route=route):
                    response = self.client.get(route)
                    self.assertIn(b'mailto:support@example.com', response.data)
                    self.assertIn(b"support@example.com", response.data)

        with patch.dict(app.config, {"CONTACT_EMAIL": ""}):
            response = self.client.get("/privacy")
        self.assertIn(b"Set CONTACT_EMAIL in the deployment environment", response.data)

    def test_footer_links_render_on_login_and_signed_in_pages(self):
        login = self.client.get("/")
        self.assertIn(b'href="/privacy"', login.data)
        self.assertIn(b'href="/terms"', login.data)

        with self.client.session_transaction() as browser_session:
            browser_session["user_name"] = "Test User"
        dashboard = self.client.get("/")
        self.assertEqual(dashboard.status_code, 200)
        self.assertIn(b'href="/privacy"', dashboard.data)
        self.assertIn(b'href="/terms"', dashboard.data)
        welcome = self.client.get("/welcome")
        self.assertEqual(welcome.status_code, 200)
        self.assertIn(b'href="/privacy"', welcome.data)
        self.assertIn(b'href="/terms"', welcome.data)


if __name__ == "__main__":
    unittest.main()
