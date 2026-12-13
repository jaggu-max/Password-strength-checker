# Machine Learning-Based Password Strength Checker

A web application that classifies a password as **Weak**, **Medium** or **Strong** using machine learning.
Built to follow the project presentation (Mini Project Review 2: System Design and Implementation).

- **Frontend:** HTML, CSS, JavaScript
- **Backend:** Python Flask (REST API)
- **Machine learning:** scikit-learn (Decision Tree, Random Forest, Logistic Regression)
- **Data processing:** Pandas, NumPy (+ imbalanced-learn for SMOTE)

---

## 1. Project structure

```
password-strength-checker/
├── app.py                      Flask application (routes, validation, model loading)
├── requirements.txt            Python dependencies
├── .env.example                Local environment-variable template
├── README.md                   This file
├── ml/
│   ├── feature_extraction.py   Feature extraction (used by BOTH training and Flask)
│   ├── generate_dataset.py     Builds the labelled dataset (data/password_dataset.csv)
│   └── train_model.py          Trains, compares and saves the models
├── data/
│   ├── password_dataset.csv    Labelled dataset (password, strength)
│   ├── common_passwords.txt    List of very common passwords
│   └── common_words.txt        Dictionary words used for pattern detection
├── models/
│   ├── model.pkl               Saved best model (loaded by Flask)
│   └── metrics.json            Measured results of all 3 models (shown on the website)
├── templates/                  Application, login, and legal pages
├── public/static/css/style.css Responsive paper-and-forest technical UI
├── public/static/js/app.js     Frontend logic (calls the Flask API)
├── public/static/img/mosaic.svg Repeating technical grid background
└── tests/                      Unit tests + API integration tests
```

---

## 2. Installation

Requires **Python 3.9 or newer**.

**Windows (Command Prompt / PowerShell)**
```bash
cd password-strength-checker
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env
```

**macOS / Linux**
```bash
cd password-strength-checker
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` with the Google OAuth values and a long random `FLASK_SECRET_KEY`.
The `.env.example` contains the Client ID read from your local OAuth JSON;
copy the `client_secret` value into `.env` locally. Keep the secret only in
`.env` or your hosting provider's environment settings. Never commit the
credentials JSON or `.env`.

---

## 3. Run the application

The project already includes a generated dataset and a trained model. Set
`FLASK_SECRET_KEY`, `GOOGLE_CLIENT_ID`, and `GOOGLE_CLIENT_SECRET` before
starting the app. You can use the `.env` file created above, or set the values
directly in PowerShell:

```powershell
$env:FLASK_SECRET_KEY = python -c "import secrets; print(secrets.token_urlsafe(48))"
$env:GOOGLE_CLIENT_ID = "your-client-id.apps.googleusercontent.com"
$env:GOOGLE_CLIENT_SECRET = "your-client-secret"
$env:FLASK_HTTPS = "false"
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

### Install as an app

The app includes a web manifest, an app icon, and a service worker. On
Chrome or Edge, open the site over `localhost` or HTTPS and use **Install app**
in the dashboard header when the browser offers installation. On iOS, use
Safari's Share menu and choose **Add to Home Screen**. Static files and a
generic offline page are cached; authenticated pages and password-check
requests are never cached, so checking passwords still requires a connection.

### Google OAuth setup

Google login is handled by this Flask application using Authlib. Set
`GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `FLASK_SECRET_KEY`, and
`GOOGLE_REDIRECT_URI` in the hosting provider's environment settings. Do not
put real values in `.env.example` or commit them.

When deploying this Flask app to Vercel, set the Vercel project's **Root
Directory** to `password-strength-checker`. Set `GOOGLE_REDIRECT_URI` to the
exact HTTPS callback URL for the deployed app:

```text
http://127.0.0.1:5000/login/google/callback
https://<your-vercel-domain>/login/google/callback
```

Add the same callback URL to the Google Cloud Console Web OAuth client's
**Authorized redirect URIs**. For local development, also register the
localhost callback. Vercel Preview deployments have different hostnames; to
use Google sign-in in Preview, set that Preview URL as `GOOGLE_REDIRECT_URI`
and register its exact callback URL too.

For the existing Render deployment, Google login uses the Flask backend
callback, not a separate Vercel frontend URL. Render's `RENDER_EXTERNAL_URL`
can construct the callback when `GOOGLE_REDIRECT_URI` is unset. If Render
shows a different service URL, use that host in Google Cloud Console instead.
Add your Google account as a test user if the OAuth consent screen is still in
testing mode.

To test locally, start the app, visit **http://127.0.0.1:5000**, and select
**Continue with Google**. After consent, you should arrive at the password
checker dashboard. The session contains the Google subject, name, verified
email, and (when available) HTTPS profile-picture URL; access tokens are not
stored in the Flask session. Use **Log out** to clear the session.

### Login

The home page opens the login screen. Enter a name and use the demo password
`Admin@123`, then continue from the welcome screen to the existing checker.
The dashboard and password-checking API require an authenticated session.

For local development, the default credential is intentionally simple. You can
override it with `PASSWORD_CHECKER_LOGIN_PASSWORD`. `FLASK_SECRET_KEY` is the
preferred Flask session-signing key; the older `PASSWORD_CHECKER_SECRET_KEY`
is still accepted as a compatibility fallback. For example, in PowerShell:

```powershell
$env:PASSWORD_CHECKER_LOGIN_PASSWORD = "your-local-password"
$env:FLASK_SECRET_KEY = "a-long-random-secret"
python app.py
```

Set `FLASK_HTTPS=true` when serving over HTTPS to enable the secure session
cookie flag. This single shared demo password is not a production
authentication system.

### Deploy to Render

The GitHub repository keeps this Flask app in the `password-strength-checker/`
subdirectory. The repository-root `render.yaml` configures that as Render's
Root Directory, pins Python to 3.11.11, installs `requirements.txt`, and starts
the app with Gunicorn. Configure `FLASK_SECRET_KEY`, `GOOGLE_CLIENT_ID`, and
`GOOGLE_CLIENT_SECRET` in Render's environment settings when prompted by the
Blueprint. Also set `PASSWORD_CHECKER_LOGIN_PASSWORD` to a non-demo password.
`FLASK_HTTPS=true` enables secure session cookies. Once deployed, confirm the
service's public URL in Render and make sure its callback URI is listed in
Google Cloud Console's Authorized redirect URIs. The currently configured
Render hostname returned HTTP 502 during this implementation, so verify the
service is healthy before testing OAuth.

### Deploy to Vercel

The Vercel project Root Directory must be `password-strength-checker`. Vercel
uses the Flask app in `app.py` as its Python function, serves frontend assets
from `public/`, and uses the Python version in `.python-version`. Configure
these environment variables for the Production environment:

- `FLASK_SECRET_KEY`: a long, unique random value.
- `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET`: from the Google Cloud Web OAuth client.
- `GOOGLE_REDIRECT_URI`: `https://<your-vercel-domain>/login/google/callback`.
- `FLASK_HTTPS`: `true`.
- `PASSWORD_CHECKER_LOGIN_PASSWORD`: a non-demo password.
- `CONTACT_EMAIL` (optional): an official contact email to show on the legal
  pages. If omitted, the pages show a configuration placeholder.

Register the exact `GOOGLE_REDIRECT_URI` in the Google Cloud OAuth client's
Authorized redirect URIs. Start Google sign-in from the same stable Vercel
hostname configured in `GOOGLE_REDIRECT_URI`; do not start on a deployment
preview URL and return to Production, because the callback runs in the target
deployment's environment and OAuth state is held in the session cookie. If
testing Preview deployments, configure their OAuth variables and matching
callback URL in the Preview environment, and authorize that exact URL in
Google Cloud Console. Keep `FLASK_SECRET_KEY` stable for each environment.

### Re-train the models (optional)

```bash
python ml/generate_dataset.py      # creates data/password_dataset.csv
python ml/train_model.py           # trains 3 models, saves models/model.pkl + models/metrics.json
```

The training script prints accuracy, precision, recall, F1-score and the confusion matrix for every model,
then picks the best one automatically. Restart `python app.py` afterwards so Flask loads the new model.

### Run the tests

```bash
python -m unittest discover -s tests -v
```

---

## 4. Using the real Kaggle dataset (recommended for your report)

The presentation refers to the Kaggle *Password Strength Classifier* dataset (000webhost leak).
That file cannot be bundled with this project, so the included dataset is **generated** (see section 6).
To train on the real file:

1. Download `data.csv` from Kaggle (columns `password`, `strength` with values 0 / 1 / 2).
2. Run:
   ```bash
   python ml/train_model.py --data path/to/data.csv --sample 150000
   ```
   `--sample` uses a random subset to keep grid search fast; remove it to use every row
   (Random Forest grid search on the full file can take a long time).
3. Restart `python app.py`. The website's "Model results" section updates automatically from `models/metrics.json`.

Rows with broken CSV formatting are skipped, nulls and duplicates are removed, and labels 0/1/2 are mapped to weak/medium/strong.

---

## 5. How it works (matches the slides)

1. **User input** – the password is typed in the web page.
2. **Transmission** – JavaScript sends it as JSON to `POST /api/check`.
3. **Processing** – `ml/feature_extraction.py` converts it into 21 numerical features:
   length, uppercase / lowercase / digit / symbol counts, number of character classes,
   unique-character ratio, repeated characters, longest repeat run, sequences (abc, 123, qwerty),
   Shannon entropy, character-set size, total entropy, dictionary-word hit (leet-speak aware),
   common-password flag, leet count, trailing digits and character ratios.
4. **Prediction** – the saved model in `models/model.pkl` predicts weak / medium / strong.
5. **Feedback** – the page shows the category, a strength indicator, analysis and improvement tips.

### Training pipeline (`ml/train_model.py`)

| Step | What happens |
|---|---|
| Cleaning | null removal, de-duplication, label mapping |
| Split | stratified **70% train / 10% validation / 20% test** |
| Balancing | **SMOTE on training data only** (inside the cross-validation pipeline; never applied to validation/test or to live scoring) |
| Tuning | `GridSearchCV`, 3-fold cross-validation, scored on weighted F1 |
| Models | Decision Tree, Random Forest, Logistic Regression (with feature scaling) |
| Selection | best **validation weighted F1** (accuracy breaks ties) |
| Reporting | accuracy, precision, recall, F1, confusion matrix on the test set |

### API

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Login page when signed out; password checker dashboard when signed in |
| GET / POST | `/login` | Sign in with a name and the configured demo password |
| GET | `/login/google` | Start Google OpenID Connect sign-in |
| GET | `/login/google/callback` | Verify Google sign-in and create a session |
| GET | `/privacy` | Public privacy policy |
| GET | `/terms` | Public terms of service |
| GET | `/welcome` | Personalized welcome screen |
| POST | `/logout` | End the current session |
| POST | `/api/check` | Authenticated JSON body `{"password": "..."}` → category, class probability, suggestions, analysis |
| GET | `/api/model-info` | Authenticated measured training results (from `models/metrics.json`) |
| GET | `/api/health` | Authenticated server / model status |

Errors return JSON with a clear message: `400` (empty, wrong type, too long – max 128 chars),
`405`, `413` (body too large), `415` (not JSON), `503` (model missing), `500` (generic).

---

## 6. Important notes (please read before presenting)

- **The bundled dataset is generated, not the Kaggle data.** Its labels come from a documented scoring policy
  in `ml/generate_dataset.py`. Because the labels are rule-based, the models score very high; this shows they
  have learned the policy, **not** that they predict real-world cracking resistance. All numbers shown on the
  website come from `models/metrics.json`, written by the real training run. None are hard-coded.
- **The best model is chosen by measurement.** On the bundled dataset this is not necessarily Random Forest,
  even though the slides name it the champion model. Check `models/metrics.json` after training and describe
  your actual result in the report. With the Kaggle dataset the winner may differ.
- **TF-IDF character n-grams** (mentioned on the feature-extraction slide) are **not** used. The model uses
  21 numerical features, which keeps the model small and the live prediction fast. They can be added later.

---

## 7. Security and privacy

- Passwords are processed **in memory only**: never written to disk, never logged, never echoed back in responses or errors.
- Flask runs with `debug=False`; error responses are generic and contain no tracebacks.
- API responses are sent with `Cache-Control: no-store`; the browser request uses `cache: "no-store"` and omits cookies.
- Checker passwords are sent only to the authenticated API, are not stored in cookies or localStorage, and are not included in session data. Same-origin requests include the signed, HTTP-only session cookie; no analytics are used.
- Request bodies above 4 KB are rejected.
- This is a learning project. For real systems, send passwords only over HTTPS, and never reuse the password you test here.

---

## 8. Testing phases (from the slides)

| Phase | Where |
|---|---|
| 1. Unit testing – feature extraction (e.g. entropy) | `tests/test_features.py` |
| 2. Integration testing – Flask routes → ML prediction, `200 OK` | `tests/test_api.py` |
| 3. User acceptance testing – UI responsiveness, clarity of suggestions | Try it in the browser on desktop and mobile |
