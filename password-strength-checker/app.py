"""
Flask backend for the ML-Based Password Strength Checker.

Routes
  GET  /                 the web page
  POST /api/check        JSON {"password": "..."}  ->  predicted category
  GET  /api/model-info   training metrics (read from models/metrics.json)
  GET  /api/health       simple status check

PRIVACY: passwords are processed in memory only. They are never written to
disk, never logged, and never included in error messages.
"""

import hmac
import json
import logging
import os
from datetime import timedelta
from functools import wraps
from urllib.parse import urlparse
from dotenv import load_dotenv

import joblib
from authlib.integrations.base_client.errors import OAuthError
from authlib.integrations.flask_client import OAuth
from requests.exceptions import RequestException
from flask import (
    Flask,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)

from ml.feature_extraction import (
    FEATURE_NAMES,
    build_suggestions,
    extract_features,
    features_to_vector,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "models", "metrics.json")
STATIC_DIR = os.path.join(BASE_DIR, "public", "static")

load_dotenv(os.path.join(BASE_DIR, ".env"))

MAX_PASSWORD_LENGTH = 128

app = Flask(
    __name__,
    static_folder=STATIC_DIR,
    static_url_path="/static",
)
secret_key = (
    os.environ.get("FLASK_SECRET_KEY")
    or os.environ.get("PASSWORD_CHECKER_SECRET_KEY")
)
deployed_environment = bool(os.environ.get("RENDER") or os.environ.get("VERCEL"))
if deployed_environment and not secret_key:
    raise RuntimeError("FLASK_SECRET_KEY must be configured on the deployed service.")
app.secret_key = secret_key or os.urandom(32)
LOGIN_PASSWORD = os.environ.get("PASSWORD_CHECKER_LOGIN_PASSWORD")
if deployed_environment and not LOGIN_PASSWORD:
    raise RuntimeError(
        "PASSWORD_CHECKER_LOGIN_PASSWORD must be configured on the deployed service."
    )
LOGIN_PASSWORD = LOGIN_PASSWORD or "Admin@123"
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("FLASK_HTTPS", "").lower() == "true",
    PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
    GOOGLE_CLIENT_ID=(os.environ.get("GOOGLE_CLIENT_ID") or "").strip() or None,
    GOOGLE_CLIENT_SECRET=(os.environ.get("GOOGLE_CLIENT_SECRET") or "").strip() or None,
    GOOGLE_REDIRECT_URI=(os.environ.get("GOOGLE_REDIRECT_URI") or "").strip() or None,
    RENDER_EXTERNAL_URL=os.environ.get("RENDER_EXTERNAL_URL"),
    CONTACT_EMAIL=os.environ.get("CONTACT_EMAIL", "").strip(),
)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024  # request bodies above 4 KB are rejected

oauth = OAuth(app)
google = oauth.register(
    name="google",
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_id=app.config["GOOGLE_CLIENT_ID"],
    client_secret=app.config["GOOGLE_CLIENT_SECRET"],
    client_kwargs={"scope": "openid email profile"},
)

# Werkzeug logs only the request line ("POST /api/check ..."), never the body.
# We keep it at INFO and never log anything derived from the password ourselves.
logging.getLogger("werkzeug").setLevel(logging.INFO)


# ------------------------------------------------------------ model loading
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    bundle = joblib.load(MODEL_PATH)
    # Integration check from the slides: feature vector shape must match training.
    if list(bundle["feature_names"]) != list(FEATURE_NAMES):
        raise RuntimeError(
            "models/model.pkl was trained with different features. "
            "Run: python ml/train_model.py"
        )
    return bundle


try:
    BUNDLE = load_model()
except Exception as exc:  # keep the site up and explain the problem
    BUNDLE = None
    print(f"[startup] Could not load model: {exc}")

if BUNDLE is None:
    print("[startup] No trained model found. Run: python ml/generate_dataset.py "
          "&& python ml/train_model.py")


# ------------------------------------------------------------------ helpers
def error(message, status):
    return jsonify({"error": message}), status


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_name"):
            if request.path.startswith("/api/"):
                return error("Please log in to continue.", 401)
            return redirect(url_for("index"))
        return view(*args, **kwargs)
    return wrapped


@app.after_request
def add_headers(resp):
    # Responses can contain feedback about a password -> never cache them.
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    return resp


@app.get("/service-worker.js")
def service_worker():
    response = send_from_directory(
        os.path.join(STATIC_DIR, "js"),
        "service-worker.js",
        mimetype="application/javascript",
    )
    response.headers["Cache-Control"] = "no-cache"
    response.headers["Service-Worker-Allowed"] = "/"
    return response


def google_callback_uri():
    if app.config["GOOGLE_REDIRECT_URI"]:
        return app.config["GOOGLE_REDIRECT_URI"]
    callback_path = url_for("google_callback")
    if app.config["RENDER_EXTERNAL_URL"]:
        return app.config["RENDER_EXTERNAL_URL"].rstrip("/") + callback_path
    scheme = "https" if app.config["SESSION_COOKIE_SECURE"] else "http"
    return url_for("google_callback", _external=True, _scheme=scheme)


def google_login_error(message, status):
    return render_template(
        "login.html", error_message=message, name=""
    ), status


def missing_google_oauth_settings():
    setting_names = ("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET")
    return [name for name in setting_names if not app.config.get(name)]


def google_oauth_deployment_context():
    deployment_url = os.environ.get("VERCEL_URL")
    return f"Vercel deployment {deployment_url}" if deployment_url else "this server"


# ------------------------------------------------------------------- routes
@app.get("/")
def index():
    if not session.get("user_name"):
        return render_template("login.html", error_message=None, name="")
    return render_template("index.html", model_ready=BUNDLE is not None)


@app.get("/privacy")
def privacy_policy():
    return render_template(
        "privacy.html",
        contact_email=app.config["CONTACT_EMAIL"],
    )


@app.get("/terms")
def terms_of_service():
    return render_template(
        "terms.html",
        contact_email=app.config["CONTACT_EMAIL"],
    )


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_name"):
        return redirect(url_for("welcome"))

    name = ""
    error_message = None
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        password = request.form.get("password", "")
        if not name or len(name) > 80:
            error_message = "Please enter your name (up to 80 characters)."
        elif not hmac.compare_digest(password, LOGIN_PASSWORD):
            error_message = "Incorrect password. Please try again."
        else:
            session.clear()
            session["user_name"] = name
            session.permanent = True
            return redirect(url_for("welcome"))

    return render_template("login.html", error_message=error_message, name=name)


@app.get("/login/google")
def login_google():
    missing_settings = missing_google_oauth_settings()
    if missing_settings:
        app.logger.error(
            "Google OAuth authorization unavailable on %s; "
            "missing environment variable(s): %s",
            google_oauth_deployment_context(),
            ", ".join(missing_settings),
        )
        return google_login_error(
            "Google sign-in is not configured on this server.", 503
        )
    missing_redirect_uri = (
        bool(os.environ.get("VERCEL"))
        and not app.config["GOOGLE_REDIRECT_URI"]
    )
    if missing_redirect_uri:
        app.logger.error(
            "Google OAuth authorization unavailable on %s; "
            "missing environment variable: GOOGLE_REDIRECT_URI",
            google_oauth_deployment_context(),
        )
        return google_login_error(
            "Google sign-in redirect URI is not configured on this server.", 503
        )
    try:
        response = google.authorize_redirect(google_callback_uri())
        app.logger.info("Google OAuth authorization redirect initiated.")
        return response
    except OAuthError as exc:
        app.logger.warning(
            "Google OAuth authorization redirect failed (%s).",
            type(exc).__name__,
        )
        return google_login_error(
            "Google sign-in could not be started. Please try again.", 502
        )
    except RequestException as exc:
        app.logger.error(
            "Google OAuth authorization metadata request failed (%s).",
            type(exc).__name__,
        )
        return google_login_error(
            "Google sign-in could not be started. Please try again.", 502
        )


@app.get("/login/google/callback")
def google_callback():
    missing_settings = missing_google_oauth_settings()
    if missing_settings:
        app.logger.error(
            "Google OAuth callback unavailable on %s; "
            "missing environment variable(s): %s",
            google_oauth_deployment_context(),
            ", ".join(missing_settings),
        )
        return google_login_error(
            "Google sign-in is not configured on this server.", 503
        )
    try:
        token = google.authorize_access_token()
    except OAuthError as exc:
        app.logger.warning(
            "Google OAuth callback failed (%s).",
            type(exc).__name__,
        )
        return google_login_error(
            "Google sign-in was not completed. Please try again.", 400
        )
    except RequestException as exc:
        app.logger.error(
            "Google OAuth token or user-info request failed (%s).",
            type(exc).__name__,
        )
        return google_login_error(
            "Google sign-in could not be completed. Please try again.", 502
        )

    userinfo = token.get("userinfo") if isinstance(token, dict) else None
    if (
        not isinstance(userinfo, dict)
        or not isinstance(userinfo.get("sub"), str)
        or not userinfo["sub"]
        or not isinstance(userinfo.get("email"), str)
        or not userinfo["email"]
        or userinfo.get("email_verified") is not True
    ):
        app.logger.warning(
            "Google OAuth callback rejected: missing or unverified profile fields."
        )
        return google_login_error(
            "Google did not provide a verified account. Please try again.", 400
        )

    email = userinfo["email"]
    name = userinfo.get("name")
    picture = userinfo.get("picture")
    session.clear()
    session["user_id"] = userinfo["sub"]
    session["user_name"] = name.strip() if isinstance(name, str) and name.strip() else email
    session["user_email"] = email
    if isinstance(picture, str) and urlparse(picture).scheme == "https":
        session["user_picture"] = picture
    session["auth_provider"] = "google"
    session.permanent = True
    app.logger.info("Google OAuth callback completed; authenticated session created.")
    return redirect(url_for("index"))


@app.get("/welcome")
@login_required
def welcome():
    return render_template("welcome.html", user_name=session["user_name"])


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))


@app.get("/api/health")
@login_required
def health():
    return jsonify({
        "status": "ok" if BUNDLE else "model_missing",
        "model": BUNDLE["model_name"] if BUNDLE else None,
    })


@app.get("/api/model-info")
@login_required
def model_info():
    if not os.path.exists(METRICS_PATH):
        return error("Model metrics not found. Run python ml/train_model.py", 404)
    with open(METRICS_PATH, encoding="utf-8") as fh:
        return jsonify(json.load(fh))


@app.post("/api/check")
@login_required
def check_password():
    if BUNDLE is None:
        return error("The ML model is not available on the server. "
                     "Run python ml/train_model.py and restart.", 503)

    if not request.is_json:
        return error("Request must be JSON with a 'password' field.", 415)

    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "password" not in data:
        return error("Missing 'password' field.", 400)

    password = data["password"]
    if not isinstance(password, str):
        return error("Password must be text.", 400)
    if len(password) == 0:
        return error("Please enter a password to check.", 400)
    if len(password) > MAX_PASSWORD_LENGTH:
        return error(f"Password is too long (maximum {MAX_PASSWORD_LENGTH} characters).", 400)

    try:
        feats = extract_features(password)
        vector = features_to_vector(feats)
        model = BUNDLE["model"]
        class_names = BUNDLE["class_names"]

        pred_index = int(model.predict(vector)[0])
        probs = model.predict_proba(vector)[0]
        classes = [int(c) for c in model.classes_]
        prob_map = {class_names[c]: round(float(p), 4) for c, p in zip(classes, probs)}
    except Exception:
        # Deliberately generic: never echo the password or a traceback to the client.
        return error("Something went wrong while analysing the password.", 500)

    return jsonify({
        "category": class_names[pred_index],
        "confidence": prob_map.get(class_names[pred_index], 0.0),
        "probabilities": prob_map,
        "suggestions": build_suggestions(password, feats),
        "analysis": {
            "length": feats["length"],
            "uppercase": feats["n_upper"],
            "lowercase": feats["n_lower"],
            "digits": feats["n_digits"],
            "symbols": feats["n_symbols"],
            "repeated_chars": feats["repeated_chars"],
            "entropy_bits_per_char": round(feats["entropy_per_char"], 2),
            "charset_size": feats["charset_size"],
            "dictionary_word": bool(feats["has_dictionary_word"]),
            "common_password": bool(feats["is_common_password"]),
        },
        "model": BUNDLE["model_name"],
    })


@app.errorhandler(404)
def not_found(_e):
    return error("Not found.", 404)


@app.errorhandler(405)
def method_not_allowed(_e):
    return error("Method not allowed.", 405)


@app.errorhandler(413)
def too_large(_e):
    return error("Request too large.", 413)


@app.errorhandler(500)
def server_error(_e):
    return error("Internal server error.", 500)


if __name__ == "__main__":
    # debug=False: the debugger can expose request data in tracebacks.
    app.run(host="127.0.0.1", port=5000, debug=False)
