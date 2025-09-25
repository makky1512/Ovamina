# ============================================================
# app.py — Ovamina (PCOS) · Chatbot (API toggle) + Quiz (local/API toggle)
# ============================================================
# Labels guide:
#   [A] APP / ENV / DB SETUP
#   [B] AUTH (register/login/forgot/reset)
#   [C] MODEL + SURVEY + PREDICT + RESULT
#   [D] CHATBOT (local tiers & Groq via CHATBOT_GROQ)
#   [E] QUIZ (robust; local bank by default)
#   [F] DIAGNOSTICS
# ------------------------------------------------------------

# [A] APP / ENV / DB SETUP
# ------------------------------------------------------------
from dotenv import load_dotenv
load_dotenv()

import os, json, uuid, pickle, sqlite3, secrets, time, re, random
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
from werkzeug.security import generate_password_hash, check_password_hash
from flask import (
    Flask, render_template, render_template_string, request,
    redirect, url_for, session, flash, jsonify, abort
)

app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = os.environ.get("OVAMINA_SECRET", "change-me-in-prod")
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

# ---- ENV toggles
QUIZ_PUBLIC = os.getenv("QUIZ_PUBLIC", "0") == "1"   # allow quiz without login (dev)
CHATBOT_GROQ = os.getenv("CHATBOT_GROQ", "0") == "1" # chatbot uses API
QUIZ_GROQ    = os.getenv("QUIZ_GROQ",    "1") == "1" # quiz uses API (default on)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL   = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

# --- Utils for password reset delivery (dev logs only) ---
DEV_MODE = os.getenv("FLASK_DEBUG", "0") == "1"

def _send_reset_email_stub(username: str, email: str, token: str):
    """
    Dev-only helper: simulate email delivery by logging the reset token.
    In production, replace this with real email sending (SMTP/API).
    """
    if DEV_MODE:
        reset_url = f"/reset?user={username}&token={token}"
        print(f"[DEV ONLY] Password reset for {username} <{email}>: token={token} url={reset_url}")

# ---- DB: users (SQLite)
DB_PATH = os.environ.get("OVAMINA_DB", "users.db")

def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    with db() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS users(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              username TEXT UNIQUE NOT NULL,
              email TEXT,
              pw_hash TEXT NOT NULL,
              reset_token TEXT,
              reset_exp INTEGER
            )
        """)
    try:
        create_user("demo", "demo@example.com", "demo123")
    except Exception:
        pass

def create_user(username: str, email: str, password: str):
    with db() as con:
        con.execute(
            "INSERT INTO users(username,email,pw_hash) VALUES(?,?,?)",
            (username, email, generate_password_hash(password))
        )

def find_user(username: str):
    with db() as con:
        cur = con.execute("SELECT * FROM users WHERE username=?", (username,))
        return cur.fetchone()

def authenticate(username: str, password: str) -> bool:
    u = find_user(username)
    return bool(u and check_password_hash(u["pw_hash"], password))

def make_reset_token(username: str, ttl_minutes: int = 20):
    token = secrets.token_urlsafe(12)
    exp = int(time.time()) + ttl_minutes * 60
    with db() as con:
        con.execute("UPDATE users SET reset_token=?, reset_exp=? WHERE username=?",
                    (token, exp, username))
    return token, exp

def reset_password(username: str, token: str, new_password: str):
    with db() as con:
        cur = con.execute("SELECT reset_token, reset_exp FROM users WHERE username=?", (username,))
        row = cur.fetchone()
        if not row:
            return False, "User not found"
        if not row["reset_token"] or token != row["reset_token"]:
            return False, "Invalid token"
        if int(time.time()) > (row["reset_exp"] or 0):
            return False, "Token expired"
        con.execute(
            "UPDATE users SET pw_hash=?, reset_token=NULL, reset_exp=NULL WHERE username=?",
            (generate_password_hash(new_password), username)
        )
    return True, "Password updated"

def is_logged_in() -> bool:
    return "user" in session

def _auth_ok() -> bool:
    """Allow public quiz access in dev if QUIZ_PUBLIC=1, else require login."""
    return QUIZ_PUBLIC or is_logged_in()

# init DB now
init_db()

# [B] AUTH (register/login/forgot/reset)
# ------------------------------------------------------------
@app.get("/login")
def login():
    if is_logged_in():
        return redirect(url_for("info_page"))
    return render_template("login.html", logged_in=False)

@app.post("/login")
def do_login():
    u = (request.form.get("username") or "").strip()
    p = (request.form.get("password") or "")
    if authenticate(u, p):
        session["user"] = u
        flash("Logged in successfully.", "success")
        return redirect(url_for("questionnaire"))
    flash("Invalid credentials.", "error")
    return redirect(url_for("login"))

@app.get("/logout")
def logout():
    session.pop("user", None)
    flash("Logged out.", "info")
    return redirect(url_for("info_page"))

@app.post("/auth/register")
def auth_register():
    data = request.get_json(silent=True) or {}
    u = (data.get("username") or "").strip()
    e = (data.get("email") or "").strip()
    p = (data.get("password") or "")
    if not u or not p:
        return jsonify({"message": "Username and password required"}), 400
    if find_user(u):
        return jsonify({"message": "Username already exists"}), 400
    try:
        create_user(u, e, p)
        return jsonify({"message": "Registered"})
    except Exception as ex:
        return jsonify({"message": f"Error: {ex}"}), 500

@app.post("/auth/login")
def auth_login():
    data = request.get_json(silent=True) or {}
    u = (data.get("username") or "").strip()
    p = (data.get("password") or "")
    if authenticate(u, p):
        session["user"] = u
        return jsonify({"message": "Logged in"})
    return jsonify({"message": "Invalid credentials"}), 401


@app.post("/auth/forgot")
def auth_forgot():
    data = request.get_json(silent=True) or {}
    u = (data.get("username") or "").strip()
    generic_msg = "If the account exists, a password reset message has been sent."

    if not u:
        return jsonify({"message": generic_msg}), 200

    user_row = find_user(u)
    if user_row:
        try:
            token, exp = make_reset_token(u)
            # --- DEV PRINT
            print(f"[DEV ONLY] Password reset for {u} <{user_row['email'] or ''}>: "
                  f"token={token} url=/reset?user={u}&token={token}")
        except Exception as e:
            print(f"[WARN] forgot flow error for {u}: {e}")

    return jsonify({"message": generic_msg}), 200


@app.post("/auth/reset")
def auth_reset():
    data = request.get_json(silent=True) or {}
    u   = (data.get("username") or "").strip()
    tok = (data.get("token")    or "")
    npw = (data.get("new_password") or "")

    ok, msg = reset_password(u, tok, npw)

    
    if ok:
        return jsonify({"message": "Password has been reset."}), 200
    else:
        print(f"[WARN] reset failed for user={u}: {msg}")
        return jsonify({"message": "Unable to reset password. Please request a new link."}), 400

# [C] MODEL + SURVEY + PREDICT + RESULT
# ------------------------------------------------------------
MODEL_PATH = os.environ.get("OVAMINA_MODEL", "model.pkl")
model: Optional[Any] = None
MODEL_FEATURES: Optional[List[str]] = None
try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    MODEL_FEATURES = getattr(model, "feature_names_in_", None)
    if MODEL_FEATURES is not None:
        MODEL_FEATURES = list(MODEL_FEATURES)
except Exception as e:
    print(f"[WARN] Could not load model: {e}")
    MODEL_FEATURES = None

TOPIC_TEMPLATES = {
    "causes-diagnosis": "topics/causes-diagnosis.html",
    "fertility": "topics/fertility.html",
    "periods": "topics/periods.html",
    "skin-hair": "topics/skin-hair.html",
    "long-term-health": "topics/long-term-health.html",
    "management": "topics/management.html",
    "sexual-health": "topics/sexual-health.html",
    "weight-stigma": "topics/weight-stigma.html",
}

@app.get("/")
def info_page():
    return render_template("info.html", logged_in=is_logged_in())

@app.get("/topics/<slug>")
def topic_page(slug):
    tpl = TOPIC_TEMPLATES.get(slug)
    if not tpl:
        abort(404)
    return render_template(tpl, logged_in=is_logged_in())

# ---- Survey features mapping
# ui_label
FEATURE_ALIASES: List[Tuple[str, List[str], str]] = [
    # Patient info & anthropometry
    ("Age (yrs)",            [" Age (yrs)", "Age (yrs)"],         "num"), 
    ("Weight (Kg)",          ["Weight (Kg)"],                      "num"),
    ("Height(Cm)",           ["Height(Cm) ", "Height(Cm)"],       "num"),  

    # Menstrual / ovulatory
    ("Cycle length(days)",   ["Cycle length(days)"],               "num"),

    # Laboratory tests
    ("FSH(mIU/mL)",          ["FSH(mIU/mL)"],                      "num"),
    ("LH(mIU/mL)",           ["LH(mIU/mL)"],                       "num"),
    ("AMH(ng/mL)",           ["AMH(ng/mL)"],                       "num"),

    # Ultrasound
    ("Follicle No. (L)",     ["Follicle No. (L)"],                 "num"),
    ("Follicle No. (R)",     ["Follicle No. (R)"],                 "num"),
    ("Avg. F size (L) (mm)", ["Avg. F size (L) (mm)"],             "num"),
    ("Avg. F size (R) (mm)", ["Avg. F size (R) (mm)"],             "num"),
    ("Endometrium (mm)",     ["Endometrium (mm)"],                 "num"),

    # Clinical signs & lifestyle (Y/N)
    ("Weight gain(Y/N)",     ["Weight gain(Y/N)"],                 "yn"),
    ("hair growth(Y/N)",     ["hair growth(Y/N)"],                 "yn"),
    ("Skin darkening (Y/N)", ["Skin darkening (Y/N)"],             "yn"),
    ("Hair loss(Y/N)",       ["Hair loss(Y/N)"],                   "yn"),
    ("Pimples(Y/N)",         ["Pimples(Y/N)"],                     "yn"),
    ("Fast food (Y/N)",      ["Fast food (Y/N)"],                  "yn"),
    ("Reg.Exercise(Y/N)",    ["Reg.Exercise(Y/N)"],                "yn"),
]


def _resolve_feature_specs() -> List[Tuple[str, str, str]]:
    out = []
    for ui_label, candidates, kind in FEATURE_ALIASES:
        chosen = candidates[0]
        if MODEL_FEATURES:
            for c in candidates:
                if c in MODEL_FEATURES:
                    chosen = c
                    break
        out.append((ui_label, chosen, kind))
    return out

FEATURE_SPECS = _resolve_feature_specs()
UI_FEATURES = [lbl for (lbl, _k, _t) in FEATURE_SPECS]
LABEL_TO_KEY = {lbl: key for (lbl, key, _t) in FEATURE_SPECS}
LABEL_TO_KIND = {lbl: t for (lbl, _k, t) in FEATURE_SPECS}
# --- Ultrasound questions (optional):
OPTIONAL_LABELS = [lbl for (lbl, _k, _t) in FEATURE_SPECS[7:12]]

DEFAULTS_OPTIONAL = {}
try:
    
    for lbl in OPTIONAL_LABELS:
        key = LABEL_TO_KEY[lbl]
        if "Follicle No." in lbl:
            DEFAULTS_OPTIONAL[key] = 5.0   # typical count threshold-ish
        elif "Avg. F size" in lbl:
            DEFAULTS_OPTIONAL[key] = 5.0    # mm, placeholder
        elif "Endometrium" in lbl:
            DEFAULTS_OPTIONAL[key] = 8.0    # mm, mid-cycle-ish placeholder
        else:
            DEFAULTS_OPTIONAL[key] = 0.0
except Exception:
    pass

def _coerce_value(label: str, raw: str) -> Optional[float]:
    kind = LABEL_TO_KIND.get(label, "num")
    if raw is None or raw == "":
        # Allow blanks ONLY for the declared optional labels
        if label in OPTIONAL_LABELS and kind == "num":
            return None  # we’ll impute later
        raise ValueError(f"Missing value for '{label}'")
    if kind == "yn":
        if raw not in {"0", "1"}:
            raise ValueError(f"Invalid Y/N for '{label}': {raw}")
        return float(raw)
    return float(raw)


def _build_input_df(form_data: Dict[str, str]) -> pd.DataFrame:
    parsed: Dict[str, Optional[float]] = {}
    for lbl in UI_FEATURES:
        parsed[LABEL_TO_KEY[lbl]] = _coerce_value(lbl, form_data.get(lbl))

   
    for key, val in list(parsed.items()):
        if val is None:
            parsed[key] = DEFAULTS_OPTIONAL.get(key, 0.0)

    if MODEL_FEATURES:
        row = [parsed.get(col, DEFAULTS_OPTIONAL.get(col, 0.0)) for col in MODEL_FEATURES]
        return pd.DataFrame([row], columns=MODEL_FEATURES)

    cols = [k for (_lbl, k, _t) in FEATURE_SPECS]
    return pd.DataFrame([[parsed.get(k, DEFAULTS_OPTIONAL.get(k, 0.0)) for k in cols]], columns=cols)


def _risk_tier(prob_pct: float) -> str:
    if prob_pct >= 75: return "high"
    if prob_pct >= 50: return "risk"
    if prob_pct >= 25: return "low"
    return "very_low"

def _risk_label_from_tier(t: str) -> str:
    return {
        "high": "High risk (75–100)",
        "risk": "Risk (50–74)",
        "low": "Low risk (25–49)",
        "very_low": "Very low risk (0–24)",
    }.get(t, "Very low risk (0–24)")

def _result_bucket(proba: float) -> str:
    return _risk_label_from_tier(_risk_tier(proba * 100.0))

@app.get("/questionnaire")
def questionnaire():
    if not is_logged_in():
        flash("Please log in to start the survey.", "warning")
        return redirect(url_for("login"))
    return render_template("questionnaire.html",
                           feature_specs=FEATURE_SPECS,
                           features=UI_FEATURES,
                           logged_in=True)

@app.post("/predict")
def predict():
    if not is_logged_in():
        return redirect(url_for("login"))
    if model is None:
        flash("Model not loaded. Ensure model.pkl exists.", "error")
        return redirect(url_for("questionnaire"))
    try:
        df = _build_input_df(request.form)
    except Exception as e:
        flash(f"Input error: {e}", "error")
        return redirect(url_for("questionnaire"))

    try:
        proba = float(model.predict_proba(df)[0, 1])
    except Exception:
        try:
            score = float(model.decision_function(df)[0])
            proba = 1.0 / (1.0 + np.exp(-score))
        except Exception as e:
            flash(f"Model error: {e}", "error")
            return redirect(url_for("questionnaire"))

    prob_pct = round(proba * 100.0, 1)
    session["last_prediction"] = {
        "probability": proba,
        "probability_pct": prob_pct,
        "risk_tier": _risk_tier(prob_pct),
        "result_text": _result_bucket(proba),
    }
    return redirect(url_for("result_page"))

@app.get("/result")
def result_page():
    if not is_logged_in():
        return redirect(url_for("login"))
    ctx = session.get("last_prediction")
    if not ctx:
        flash("No prediction found. Complete the survey.", "warning")
        return redirect(url_for("questionnaire"))
    pie_value = int(round(ctx["probability_pct"]))
    tier = ctx.get("risk_tier")
    result_class = {
        "high": "high-risk", "risk": "risk",
        "low": "low-risk", "very_low": "very-low-risk",
    }.get(tier, "very-low-risk")
    return render_template("result.html",
                           result_text=ctx["result_text"],
                           pie_value=pie_value,
                           result_class=result_class,
                           logged_in=True)

# [D] CHATBOT 
# ------------------------------------------------------------
# Optional Groq client (used by chatbot if CHATBOT_GROQ=1; by quiz only if QUIZ_GROQ=1)
_USE_GROQ_CLIENT = False
_groq_client = None
try:
    from groq import Groq  
    if GROQ_API_KEY:
        _groq_client = Groq(api_key=GROQ_API_KEY)
        _USE_GROQ_CLIENT = True
except Exception as e:
    print(f"[INFO] Groq not available: {e}")
    _USE_GROQ_CLIENT = False
    _groq_client = None

# Local tiered replies remain as before
TIERED_TOPICS: Dict[str, Dict[str, str]] = {
    "gp": {
        "very_low": "Your current indicators are low. Routine awareness is fine—see a GP if new symptoms appear. This is general information, not medical advice.",
        "low": "A few mild indicators are present. If irregularity persists or symptoms affect daily life, book a non-urgent GP review. This is general information, not medical advice.",
        "risk": "There are multiple signs worth monitoring. A planned GP review is sensible. This is general information, not medical advice.",
        "high": "Given your risk band, arrange a GP appointment soon to discuss evaluation. This is general information, not medical advice.",
    },
    "tests": {
        "very_low": "If symptom-free, tests are usually unnecessary. If symptoms emerge, clinicians may consider targeted labs. This is not medical advice.",
        "low": "Testing is symptom-guided; consider metabolic screening with risk factors. This is not medical advice.",
        "risk": "Bloods plus metabolic screening may be considered. This is not medical advice.",
        "high": "Expect hormonal + cardiometabolic screening with clinical assessment. This is not medical advice.",
    },
    "lifestyle": {
        "very_low": "Maintain balanced meals, regular activity, consistent sleep, stress care. This is not medical advice.",
        "low": "Routines help: fibre/protein meals, mix aerobic+resistance, regular sleep. This is not medical advice.",
        "risk": "Prioritise sustainable habits now. This is not medical advice.",
        "high": "Lifestyle change + clinical follow-up may help. This is not medical advice.",
    },
    "fertility": {
        "very_low": "Learn cycle basics; seek advice if cycles become irregular. This is not medical advice.",
        "low": "Cycle tracking helps timing. Plan a review if conception is difficult. This is not medical advice.",
        "risk": "Cycle tracking + review can help. This is not medical advice.",
        "high": "If trying to conceive, consider early review. This is not medical advice.",
    },
    "timing": {
        "very_low": "Simple calendar/app tracking may be enough. This is not medical advice.",
        "low": "Use tracking (calendar, mucus, ovulation kits if appropriate). This is not medical advice.",
        "risk": "Tracking plus review if cycles are irregular. This is not medical advice.",
        "high": "Track cycles and seek early support if unpredictable. This is not medical advice.",
    },
    "options": {
        "very_low": "Clinical options rarely needed without symptoms. This is not medical advice.",
        "low": "Options guided by symptoms; lifestyle first. This is not medical advice.",
        "risk": "Clinicians may discuss targeted options. This is not medical advice.",
        "high": "Options may include targeted therapies where appropriate. This is not medical advice.",
    },
}
TOPIC_LABELS = {
    "gp": "When to see a GP",
    "tests": "Tests",
    "lifestyle": "Lifestyle",
    "fertility": "Fertility",
    "timing": "Timing & cycle tracking",
    "options": "Clinical options",
}

def _base_choices() -> List[Dict[str, str]]:
    return [{"id": k, "label": v} for k, v in TOPIC_LABELS.items()]

def _risk_label_intro(ctx: Dict[str, Any]) -> str:
    base = "This is general information, not medical advice."
    if not ctx:
        return f"No prior result detected. {base}"
    pct = float(ctx.get("probability_pct", 0.0))
    label = _risk_label_from_tier(ctx.get("risk_tier", _risk_tier(pct)))
    return f"Model context: {pct:.1f}% estimated risk — {label}. {base}"

def _pick_topic_from_free_text(msg: str) -> Optional[str]:
    m = msg.lower()
    if any(w in m for w in ["gp", "doctor", "appointment", "see a", "consult"]): return "gp"
    if any(w in m for w in ["test", "blood", "ultrasound", "lab"]): return "tests"
    if any(w in m for w in ["diet", "exercise", "lifestyle", "sleep", "stress", "weight"]): return "lifestyle"
    if any(w in m for w in ["fertility", "pregnan", "ovulat"]): return "fertility"
    if any(w in m for w in ["timing", "cycle track", "ovulation kit"]): return "timing"
    if any(w in m for w in ["option", "treatment", "medication", "metformin", "clomi"]): return "options"
    return None

# --- Groq helpers for chatbot
CHATBOT_SYSTEM = (
    "You are Ovamina's friendly PCOS assistant. Keep answers brief, UK-aligned, informative, "
    "and general. Do not give medical advice; end with 'This is general information, not medical advice.'"
)

def _chatbot_llm_reply(user_msg: str, ctx: dict) -> str:
    if not (_groq_client and CHATBOT_GROQ and _USE_GROQ_CLIENT):
        return ""
    try:
        risk_pct = float(ctx.get("probability_pct", 0.0))
        risk_tier = ctx.get("risk_tier", "very_low")
        sys = CHATBOT_SYSTEM + f" User context: estimated risk {risk_pct:.1f}% ({risk_tier})."
        messages = [
            {"role": "system", "content": sys},
            {"role": "user", "content": user_msg.strip()[:2000]},
        ]
        completion = _groq_client.chat.completions.create(
            model=GROQ_MODEL, messages=messages, temperature=0.4, max_completion_tokens=400
        )
        return (completion.choices[0].message.content or "").strip()
    except Exception as e:
        print(f"[WARN] Chatbot Groq failed: {e}")
        return ""

@app.get("/chatbot")
def chatbot():
    if not is_logged_in():
        flash("Please log in to use the chatbot.", "warning")
        return redirect(url_for("login"))
    return render_template("chatbot.html", ctx=session.get("last_prediction"), logged_in=True)

@app.post("/chat")
def chat():
    if not is_logged_in():
        return jsonify({"messages": [{"role": "assistant", "text": "Please log in first."}], "choices": []}), 401
    payload = request.get_json(silent=True) or {}
    topic = (payload.get("topic") or "").strip().lower()
    user_msg = (payload.get("message") or "").strip()

    ctx = session.get("last_prediction") or {"probability_pct": 0.0, "risk_tier": "very_low"}
    tier = ctx.get("risk_tier", "very_low")

    if CHATBOT_GROQ and _groq_client and user_msg:
        reply = _chatbot_llm_reply(user_msg, ctx).strip()
        if reply:
            return jsonify({"messages": [{"role": "assistant", "text": reply}], "choices": _base_choices()})

    # Fallback to local tiered replies
    if topic in TIERED_TOPICS:
        chosen = topic
    elif user_msg:
        chosen = _pick_topic_from_free_text(user_msg) or "gp"
    else:
        intro = _risk_label_intro(ctx)
        return jsonify({"messages": [{"role": "assistant", "text": intro}], "choices": _base_choices()})
    text = TIERED_TOPICS[chosen][tier]
    return jsonify({"messages": [{"role": "assistant", "text": text}], "choices": _base_choices()})

@app.post("/chat/reset")
def chat_reset():
    session["chat_history"] = []
    return jsonify({"ok": True})

from typing import Dict

# Volatile server-side store 
QUIZ_STATE: Dict[str, dict] = {}

def _quiz_get(sid: str):
    return QUIZ_STATE.get(sid)

def _quiz_set(sid: str, st: dict):
    QUIZ_STATE[sid] = st

def _quiz_del(sid: str):
    QUIZ_STATE.pop(sid, None)
# [E] QUIZ (robust; local bank by default; Groq toggle by QUIZ_GROQ)
# ------------------------------------------------------------
def _extract_json_object(text: str):
    """Return first top-level JSON object { ... } in text. No recursive regex."""
    if not text:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.IGNORECASE|re.DOTALL)
    if m:
        return m.group(1)
    s = text
    start = s.find('{')
    while start != -1:
        i = start
        depth = 0
        in_str = False
        esc = False
        while i < len(s):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == '\\':
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        return s[start:i+1]
            i += 1
        start = s.find('{', start + 1)
    return None

def _safe_json_loads(s: str, fallback=None):
    if not s:
        return fallback
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?", "", s, flags=re.IGNORECASE).strip()
        s = re.sub(r"```$", "", s).strip()
    s = s.replace("\uFEFF", "")
    s = re.sub(r",\s*([}\]])", r"\1", s)
    try:
        return json.loads(s)
    except Exception:
        j = _extract_json_object(s)
        try:
            return json.loads(j) if j else fallback
        except Exception:
            return fallback

def _groq_json(messages, max_tokens=600, temperature=0.6) -> Optional[dict]:
    """Generic Groq JSON call (used by quiz only when QUIZ_GROQ=1)."""
    if not (_groq_client and _USE_GROQ_CLIENT and QUIZ_GROQ):
        return None
    try:
        completion = _groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=float(temperature),
            max_completion_tokens=int(max_tokens),
            top_p=1,
            stream=False
        )
        content = completion.choices[0].message.content
        return _safe_json_loads(content)
    except Exception as e:
        print(f"[WARN] Groq call failed: {e}")
        return None

SYSTEM_PROMPT = (
    "You are Ovamina's PCOS Knowledge Quiz generator. "
    "Return ONLY a single JSON object with keys: "
    "{\"question\": str, \"choices\": [str,str,str,str], \"answer_index\": int, "
    "\"difficulty\": \"easy\"|\"moderate\"|\"advanced\", "
    "\"tags\": [\"myth\"|\"diagnosis\"|\"lifestyle\"|\"fertility\"|\"general\"], "
    "\"rationale\": str}. "
    "Constraints: UK-aligned tone; question <=160 chars; choices short; "
    "avoid medical directives; add 'This is not medical advice.' to rationale."
)
EXPLAIN_PROMPT = (
    "Return ONLY {\"explanation\": str} (<=120 words) explaining the correct option "
    "and why others are not. End with 'This is not medical advice.'"
)

def _build_gen_prompt(topic="mixed", difficulty="easy"):
    topic_instruction = {
        "myth": "Focus on myths vs facts.",
        "diagnosis": "Focus on diagnosis basics.",
        "lifestyle": "Focus on nutrition, activity, sleep, stress.",
        "fertility": "Focus on fertility implications and care pathways.",
        "general": "General PCOS knowledge.",
        "mixed": "Mix myths, diagnosis, lifestyle, fertility, and general."
    }.get(topic, "Mix myths, diagnosis, lifestyle, fertility, and general.")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps({
            "task": "generate_question",
            "topic": topic,
            "difficulty": difficulty,
            "instruction": topic_instruction
        })}
    ]

def _build_explain_prompt(question, choices, answer_index, user_choice):
    return [
        {"role": "system", "content": EXPLAIN_PROMPT},
        {"role": "user", "content": json.dumps({
            "question": question,
            "choices": choices,
            "answer_index": int(answer_index),
            "user_choice": int(user_choice)
        })}
    ]
def _make_q_payload(st: dict, q: dict) -> dict:
    qid = str(uuid.uuid4())

    # --- shuffle choices and remap correct index ---
    choices_orig = list(q["choices"])
    order = list(range(len(choices_orig)))
    random.shuffle(order)
    choices_shuf = [choices_orig[i] for i in order]
    old_idx = int(q["answer_index"])
    new_idx = order.index(old_idx)

    server_rec = {
        "id": qid,
        "text": q["text"],
        "choices": choices_shuf,        
        "answer_index": new_idx,        
        "difficulty": q.get("difficulty", "easy"),
        "tags": q.get("tags", []),
        "rationale": q.get("rationale", "")
    }
    st.setdefault("qmap", {})[qid] = server_rec
    st.setdefault("used", []).append(q["text"])

    return {
        "question": {
            "id": qid,
            "text": server_rec["text"],
            "choices": server_rec["choices"],
            "difficulty": server_rec["difficulty"],
            "tags": server_rec["tags"],
        },
        "rationale": server_rec["rationale"],
        "chips": ["A","B","C","D","Finish quiz"][:len(server_rec["choices"])+1],
    }

# Fallback question bank (local)
FALLBACK_BANK = [
    # =========================
    # MYTH (10)
    # =========================
    {
        "question": "Myth or fact: PCOS always causes infertility.",
        "choices": ["Myth", "Fact", "Only after age 30", "Only with painful periods"],
        "answer_index": 0, "difficulty": "easy", "tags": ["myth"],
        "rationale": "Many people with PCOS conceive naturally or with support; infertility is not inevitable."
    },
    {
        "question": "Myth or fact: A single blood test can confirm PCOS.",
        "choices": ["Myth", "Fact", "Only if fasting", "Only if LH is raised"],
        "answer_index": 0, "difficulty": "easy", "tags": ["myth","diagnosis"],
        "rationale": "There is no single definitive test; diagnosis is based on history, exam, and selective tests."
    },
    {
        "question": "Myth or fact: PCOS only affects people with higher weight.",
        "choices": ["Myth", "Fact", "True in the UK only", "True in teens only"],
        "answer_index": 0, "difficulty": "easy", "tags": ["myth","general"],
        "rationale": "PCOS occurs across body sizes; metabolic features vary individually."
    },
    {
        "question": "Myth or fact: Irregular cycles mean you can’t ovulate at all.",
        "choices": ["Myth", "Fact", "Only true after 25", "Only true in summer"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["myth","fertility"],
        "rationale": "Ovulation may still occur intermittently with irregular cycles."
    },
    {
        "question": "Myth or fact: Hair and skin changes in PCOS are unrelated to hormones.",
        "choices": ["Myth", "Fact", "Only related to diet", "Only related to vitamin C"],
        "answer_index": 0, "difficulty": "easy", "tags": ["myth","general"],
        "rationale": "Androgen effects can influence hair growth/loss and acne patterns."
    },
    {
        "question": "Myth or fact: Detox teas can treat PCOS.",
        "choices": ["Myth", "Fact", "Only green tea", "Only with lemon"],
        "answer_index": 0, "difficulty": "easy", "tags": ["myth","lifestyle"],
        "rationale": "No detox tea treats PCOS; focus on sustainable habits and clinical advice if needed."
    },
    {
        "question": "Myth or fact: You must eliminate all carbohydrates for PCOS.",
        "choices": ["Myth", "Fact", "Only white bread", "Only fruit"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["myth","lifestyle"],
        "rationale": "Balanced, higher-fibre carbs can be part of supportive eating."
    },
    {
        "question": "Myth or fact: PCOS always causes pain.",
        "choices": ["Myth", "Fact", "Only if cyst ruptures", "Only in winter"],
        "answer_index": 0, "difficulty": "easy", "tags": ["myth","general"],
        "rationale": "Pain isn’t required for PCOS; symptoms vary widely."
    },
    {
        "question": "Myth or fact: PCOS is rare.",
        "choices": ["Myth", "Fact", "Only common in teens", "Only common post-menopause"],
        "answer_index": 0, "difficulty": "easy", "tags": ["myth","general"],
        "rationale": "PCOS is relatively common worldwide."
    },
    {
        "question": "Myth or fact: Weight change makes no difference in PCOS.",
        "choices": ["Myth", "Fact", "Only with supplements", "Only after surgery"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["myth","lifestyle"],
        "rationale": "Even modest, sustained weight change can improve symptoms and risks for some."
    },

    # =========================
    # DIAGNOSIS (10)
    # =========================
    {
        "question": "Which best describes PCOS diagnosis?",
        "choices": ["Clinical assessment ± tests", "A single home kit", "Pain alone", "Vitamin levels alone"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["diagnosis"],
        "rationale": "Diagnosis uses history, exam and selective investigations; no single test defines PCOS."
    },
    {
        "question": "Irregular cycles in PCOS are most often due to:",
        "choices": ["Infrequent ovulation", "Blocked tubes", "Fibroids in all cases", "Anaemia alone"],
        "answer_index": 0, "difficulty": "easy", "tags": ["diagnosis","fertility"],
        "rationale": "Oligo-/anovulation often underpins irregular cycles."
    },
    {
        "question": "A clinician assessing PCOS may consider:",
        "choices": ["Cycle pattern and symptoms", "Appendix size", "Tooth enamel", "Ear pressure"],
        "answer_index": 0, "difficulty": "easy", "tags": ["diagnosis"],
        "rationale": "Cycle history, symptoms and exam guide selective testing."
    },
    {
        "question": "Which statement is most accurate about ultrasound in PCOS?",
        "choices": ["It supports—but doesn’t solely define—diagnosis", "It confirms PCOS in isolation", "It’s required in everyone", "It’s never used"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["diagnosis"],
        "rationale": "Ultrasound may support diagnosis but isn’t definitive alone."
    },
    {
        "question": "When assessing PCOS, clinicians often also consider:",
        "choices": ["Glucose, lipids, BP over time", "Wrist length", "Eye colour", "Foot arch type"],
        "answer_index": 0, "difficulty": "advanced", "tags": ["diagnosis","general"],
        "rationale": "Long-term cardiometabolic risks are relevant for many."
    },
    {
        "question": "A common lab feature in PCOS can be:",
        "choices": ["Signs of insulin resistance", "Severe iodine deficiency", "High calcium in all", "Low haemoglobin in all"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["diagnosis","general"],
        "rationale": "Insulin resistance is common; features vary by person."
    },
    {
        "question": "Cycle tracking is helpful because it:",
        "choices": ["Informs timing and symptoms", "Replaces all tests", "Stops ovulation", "Confirms pregnancy"],
        "answer_index": 0, "difficulty": "easy", "tags": ["diagnosis","general"],
        "rationale": "It helps discussions and practical planning."
    },
    {
        "question": "A raised androgen effect may present as:",
        "choices": ["Acne or extra facial/body hair", "Blue tongue", "Ear pain", "Nosebleeds only"],
        "answer_index": 0, "difficulty": "easy", "tags": ["diagnosis","general"],
        "rationale": "Androgen-related skin and hair signs can occur."
    },
    {
        "question": "Which statement is correct about cycle length in PCOS?",
        "choices": ["Cycles may be long or irregular", "Cycles must be 28 days", "Cycles stop permanently", "Cycles are pain-free only"],
        "answer_index": 0, "difficulty": "easy", "tags": ["diagnosis"],
        "rationale": "Patterns vary; irregularity is common."
    },
    {
        "question": "A practical first step when cycles are unpredictable is:",
        "choices": ["Record bleeding and symptoms", "Daily antibiotics", "Random supplements", "Skipping meals"],
        "answer_index": 0, "difficulty": "easy", "tags": ["diagnosis","general"],
        "rationale": "Good records support care and planning."
    },

    # =========================
    # LIFESTYLE (10)
    # =========================
    {
        "question": "Which routine most supports hormonal rhythms?",
        "choices": ["Consistent sleep and activity", "Sleeping at variable times", "Energy drinks at night", "Skipping rest days"],
        "answer_index": 0, "difficulty": "easy", "tags": ["lifestyle"],
        "rationale": "Regular sleep and physical activity support cycle and energy patterns."
    },
    {
        "question": "A meal pattern that may help glucose control:",
        "choices": ["Higher fibre, balanced meals", "Only fruit juice", "Only detox teas", "Ultra-processed snacks only"],
        "answer_index": 0, "difficulty": "easy", "tags": ["lifestyle","general"],
        "rationale": "Balanced, fibre-rich meals support glucose and appetite control."
    },
    {
        "question": "Which movement target is generally helpful?",
        "choices": ["Regular moderate activity", "No movement at all", "Only weekend bursts", "Only high-caffeine workouts"],
        "answer_index": 0, "difficulty": "easy", "tags": ["lifestyle"],
        "rationale": "Routine moderate activity benefits metabolic and mental health."
    },
    {
        "question": "A practical day-to-day tip for energy dips:",
        "choices": ["Balanced meals and hydration", "Skip breakfast daily", "Sugar drinks late night", "No snacks ever"],
        "answer_index": 0, "difficulty": "easy", "tags": ["lifestyle","general"],
        "rationale": "Balanced intake and fluids help steady energy."
    },
    {
        "question": "When stress is high, which step helps?",
        "choices": ["Sleep routines and support", "Triple caffeine at night", "Stop all activity", "Ignore symptoms"],
        "answer_index": 0, "difficulty": "easy", "tags": ["lifestyle"],
        "rationale": "Stress care, sleep hygiene, and support networks matter."
    },
    {
        "question": "A realistic approach to nutrition in PCOS:",
        "choices": ["Sustainable changes over time", "Extreme crash diets", "Only supplements", "Detoxes each week"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["lifestyle"],
        "rationale": "Small, sustained shifts tend to be more effective and safer."
    },
    {
        "question": "Late-evening habits that may impair sleep:",
        "choices": ["High caffeine and screens", "Light stretching", "Reading a book", "Breathing exercises"],
        "answer_index": 0, "difficulty": "easy", "tags": ["lifestyle"],
        "rationale": "Caffeine and bright screens close to bedtime can disrupt sleep."
    },
    {
        "question": "If weight change is a goal, a helpful frame is:",
        "choices": ["Focus on habits, not perfection", "All-or-nothing diets", "Daily weigh-ins only", "Skipping meals repeatedly"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["lifestyle"],
        "rationale": "Habit-based, sustainable changes are more maintainable."
    },
    {
        "question": "A good daily hydration choice is often:",
        "choices": ["Water", "Energy shots", "Sugary sodas", "Undiluted cordial all day"],
        "answer_index": 0, "difficulty": "easy", "tags": ["lifestyle","general"],
        "rationale": "Water supports appetite and energy regulation."
    },
    {
        "question": "Which is best avoided as a sole ‘treatment’ for PCOS?",
        "choices": ["Detox plans and miracle cures", "Balanced meals", "Regular activity", "Consistent sleep"],
        "answer_index": 0, "difficulty": "easy", "tags": ["lifestyle","myth"],
        "rationale": "There is no miracle cure; sustainable routines and clinical guidance help."
    },

    # =========================
    # FERTILITY (10)
    # =========================
    {
        "question": "A common fertility challenge in PCOS is:",
        "choices": ["Infrequent ovulation", "Blocked tubes in all", "Uterine scarring in all", "Low iron only"],
        "answer_index": 0, "difficulty": "easy", "tags": ["fertility"],
        "rationale": "Oligo-/anovulation can make timing harder."
    },
    {
        "question": "Day-to-day action that may support conception chances:",
        "choices": ["Activity and cycle tracking", "High-sugar snacks", "Irregular sleep", "Stopping all carbs"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["fertility","lifestyle"],
        "rationale": "Movement and tracking can support timing and ovulation."
    },
    {
        "question": "Which sign can suggest approaching ovulation?",
        "choices": ["Cervical mucus changes", "Blue tongue", "Sudden ear pain", "Permanent headache"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["fertility","general"],
        "rationale": "Mucus patterns can indicate fertile windows. "
    },
    {
        "question": "When trying to conceive, which routine helps?",
        "choices": ["Regular sleep and stress care", "Random sleep times", "Night energy drinks", "Skipping meals"],
        "answer_index": 0, "difficulty": "easy", "tags": ["fertility","lifestyle"],
        "rationale": "Sleep and stress routines can support hormonal regularity."
    },
    {
        "question": "Which statement is most accurate about fertility in PCOS?",
        "choices": ["Often improvable with support", "Always impossible", "Always normal", "Only possible after surgery"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["fertility","myth"],
        "rationale": "Many conceive naturally or with timing/lifestyle/clinical options. "
    },
    {
        "question": "Cycle tracking apps can be useful because they:",
        "choices": ["Help note patterns and timing", "Confirm pregnancy", "Replace medical input", "Stop ovulation"],
        "answer_index": 0, "difficulty": "easy", "tags": ["fertility","general"],
        "rationale": "They support planning and discussions."
    },
    {
        "question": "Weight management may assist fertility by:",
        "choices": ["Supporting ovulation", "Changing eye colour", "Altering height", "Curing hay fever"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["fertility","lifestyle"],
        "rationale": "Sustainable change can improve ovulatory frequency in some."
    },
    {
        "question": "If cycles are very infrequent, a sensible step is to:",
        "choices": ["Track and seek timely review", "Ignore for a year", "Use daily antibiotics", "Start harsh detoxes"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["fertility","diagnosis"],
        "rationale": "Tracking plus planned review can guide options."
    },
    {
        "question": "Which is true about ovulation tests (LH kits) in PCOS?",
        "choices": ["They can be less reliable in some", "They always work perfectly", "They confirm pregnancy", "They replace all tracking"],
        "answer_index": 0, "difficulty": "advanced", "tags": ["fertility","diagnosis"],
        "rationale": "LH patterns may be atypical; combine with other tracking."
    },
    {
        "question": "If conception is difficult, next steps may include:",
        "choices": ["Clinical review and tailored options", "Unlimited supplements", "Daily detox", "High-caffeine nights"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["fertility"],
        "rationale": "Healthcare review can discuss timing, investigations and options."
    },

    # =========================
    # GENERAL / LONG-TERM HEALTH (10)
    # =========================
    {
        "question": "PCOS is associated with higher lifetime risk of:",
        "choices": ["Type 2 diabetes", "Appendicitis", "Coeliac disease in all", "Short-sightedness"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["general"],
        "rationale": "Insulin resistance increases T2D risk for many; periodic screening is often considered."
    },
    {
        "question": "Long-term risk factors more common in PCOS can include:",
        "choices": ["Dyslipidaemia and raised BP", "High calcium only", "Low haemoglobin in all", "Iodine deficiency in all"],
        "answer_index": 0, "difficulty": "advanced", "tags": ["general"],
        "rationale": "Unfavourable lipids and blood pressure may occur; risk assessment matters."
    },
    {
        "question": "A helpful routine for heart-metabolic health is:",
        "choices": ["Regular moderate activity", "Prolonged sitting", "Energy drinks daily", "Late-night caffeine"],
        "answer_index": 0, "difficulty": "easy", "tags": ["general","lifestyle"],
        "rationale": "Activity supports cardiometabolic health over time."
    },
    {
        "question": "Which day-to-day action supports weight management?",
        "choices": ["Higher-fibre meals and protein", "Skipping breakfast daily", "Ultra-processed snacks only", "Sugary drinks late night"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["general","lifestyle"],
        "rationale": "Balanced meals help appetite and glucose control."
    },
    {
        "question": "Which mental-wellbeing step is commonly useful?",
        "choices": ["Sleep, stress care, support", "Bottling up symptoms", "Night-time energy shots", "Excess screen time in bed"],
        "answer_index": 0, "difficulty": "easy", "tags": ["general","lifestyle"],
        "rationale": "Sleep and support networks help quality of life."
    },
    {
        "question": "Which statement about periods and endometrium in PCOS is accurate?",
        "choices": ["Very infrequent bleeds may need review", "Irregular cycles are harmless always", "No relation to endometrium", "Only teens are affected"],
        "answer_index": 0, "difficulty": "advanced", "tags": ["general","diagnosis"],
        "rationale": "Prolonged anovulatory intervals may warrant clinical review."
    },
    {
        "question": "A simple check-in over time can include:",
        "choices": ["Glucose, lipids, BP", "Appendix scans", "Tooth x-rays", "Ear pressure tests"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["general"],
        "rationale": "Cardiometabolic monitoring is often considered."
    },
    {
        "question": "Which day-to-day step helps reduce cardiovascular risk?",
        "choices": ["Avoid prolonged sitting", "Increase sugary drinks", "Skip movement completely", "Late-night heavy meals"],
        "answer_index": 0, "difficulty": "easy", "tags": ["general","lifestyle"],
        "rationale": "Breaking up sitting time and moving more are helpful."
    },
    {
        "question": "Skin/hair changes in PCOS are mainly driven by:",
        "choices": ["Androgen effects", "Iodine only", "Calcium only", "Sunlight only"],
        "answer_index": 0, "difficulty": "moderate", "tags": ["general"],
        "rationale": "Androgen activity influences acne and hair growth patterns."
    },
    {
        "question": "A realistic message about change in PCOS is:",
        "choices": ["Small, steady steps add up", "Only extreme plans work", "Nothing helps", "Only detoxes matter"],
        "answer_index": 0, "difficulty": "easy", "tags": ["general","lifestyle"],
        "rationale": "Sustainable adjustments often bring benefits over time."
    },
]

def _filter_bank(topic: str, difficulty: str) -> List[dict]:
    tag_map = {
        "mixed": None,
        "myth": ["myth"],
        "diagnosis": ["diagnosis"],
        "lifestyle": ["lifestyle"],
        "fertility": ["fertility"],
        "general": ["general"],
    }
    tags = tag_map.get(topic, None)
    items = [q for q in FALLBACK_BANK if (tags is None or any(t in q.get("tags", []) for t in tags))]
    if difficulty:
        items = [q for q in items if q.get("difficulty") == difficulty] or items
    return items or FALLBACK_BANK

def _next_difficulty(cur: str, correct: bool) -> str:
    order = ["easy", "moderate", "advanced"]
    i = order.index(cur) if cur in order else 0
    if correct and i < 2: return order[i+1]
    if not correct and i > 0: return order[i-1]
    return order[i]

def _generate_question(topic: str, difficulty: str, avoid: Optional[List[str]] = None) -> dict:
    """Return one question, avoiding any whose text is in `avoid`."""
    avoid = set(avoid or [])

    # Groq 
    j = _groq_json(_build_gen_prompt(topic, difficulty)) if QUIZ_GROQ else None
    if isinstance(j, dict) and all(k in j for k in ["question", "choices", "answer_index"]):
        return {
            "text": j["question"],
            "choices": j["choices"],
            "answer_index": int(j["answer_index"]),
            "difficulty": j.get("difficulty", difficulty),
            "tags": j.get("tags", []),
            "rationale": j.get("rationale", ""),
        }

    # Fallback bank 
    pool = _filter_bank(topic, difficulty)
    fresh = [q for q in pool if q["question"] not in avoid] or pool  
    q = random.choice(fresh)

    return {
        "text": q["question"],
        "choices": q["choices"],
        "answer_index": int(q["answer_index"]),
        "difficulty": q.get("difficulty", difficulty),
        "tags": q.get("tags", []),
        "rationale": q.get("rationale", ""),
    }
def _explain(
    question: str,
    choices: List[str],
    answer_index: int,
    user_choice: int,
    was_correct: bool,
    base_rationale: str = ""
) -> str:
    letters = ["A","B","C","D"]
    correct_letter = letters[answer_index] if 0 <= answer_index < len(letters) else "A"
    correct_text   = choices[answer_index] if 0 <= answer_index < len(choices) else ""

    
    tail = ""
    if QUIZ_GROQ and _groq_client and _USE_GROQ_CLIENT:
        j = _groq_json(_build_explain_prompt(question, choices, answer_index, user_choice),
                       max_tokens=250, temperature=0.2)
        if isinstance(j, dict):
            tail = (j.get("explanation") or "").strip()

    
    if not tail and base_rationale:
        tail = base_rationale.strip()

    lead = (f"Correct — {correct_letter}) {correct_text}."
            if was_correct
            else f"Wrong answer — the correct answer is {correct_letter}) {correct_text}.")

    
    if not tail:
        return f"{lead} This is not medical advice."
    return f"{lead} {tail.rstrip() if tail.endswith('.') else tail}. This is not medical advice."


@app.get("/quiz")
def quiz_page():
    if not _auth_ok():
        flash("Please log in to start the quiz.", "warning")
        return redirect(url_for("login"))
    quiz_path = os.path.join(app.template_folder or "templates", "quiz.html")
    if os.path.exists(quiz_path):
        return render_template("quiz.html", logged_in=True)
    # Fallback inline UI if template missing
    return render_template_string("""
    <!doctype html><meta charset="utf-8"><title>Ovamina · PCOS Knowledge Quiz</title>
    <style>body{font-family:system-ui;margin:40px} .box{max-width:780px;margin:auto;border:1px solid #e6e6ea;border-radius:16px;padding:20px}
    button{padding:10px 14px;border-radius:10px;border:1px solid #ddd;cursor:pointer} .primary{background:#1e88e5;color:#fff;border-color:#1e88e5}
    #out{white-space:pre-wrap;background:#f8fbff;border:1px solid #e6f0ff;padding:12px;border-radius:10px;margin-top:12px}</style>
    <div class="box"><h1>PCOS Knowledge Quiz</h1><p>Fallback: templates/quiz.html not found.</p>
    <button class="primary" id="start">Start quiz</button><div id="out"></div></div>
    <script>
      let sid=null,q=null; const $=id=>document.getElementById(id);
      $("start").onclick=async ()=>{
        const res=await fetch("{{ url_for('quiz_ai_start') }}",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({topic:"mixed",max_q:5})});
        const data=await res.json(); sid=data.session_id; q=data.question;
        $("out").textContent="First question loaded. session_id="+sid+"\\n\\n"+JSON.stringify(data,null,2);
      };
    </script>""")

@app.post("/quiz-ai/start")
def quiz_ai_start():
    if not _auth_ok():
        return jsonify({"error": "Please log in first."}), 401
    payload = request.get_json(silent=True) or {}
    topic = (payload.get("topic") or "mixed").strip().lower()
    max_q = min(int(payload.get("max_q", 8)), 10)
    sid = str(uuid.uuid4())

    q = _generate_question(topic, "easy", avoid=[])  # first one

    st = {
        "topic": topic,
        "max_q": max_q,
        "asked": 1,
        "score": 0,
        "streak": 0,
        "difficulty": q.get("difficulty", "easy"),
        "history": [],
        "used": [],      # filled in by _make_q_payload
        "qmap": {},      # authoritative questions by id
    }
    _quiz_set(sid, st)      
    
    sids = session.get("quiz_sids", [])
    sids = (sids + [sid])[-5:]  
    session["quiz_sids"] = sids

    payload = _make_q_payload(st, q)
    payload.update({
        "session_id": sid,
        "using_groq": bool(QUIZ_GROQ and _groq_client and _USE_GROQ_CLIENT),
    })
    return jsonify(payload)
@app.post("/quiz-ai/answer")
def quiz_ai_answer():
    if not _auth_ok():
        return jsonify({"error": "Please log in first."}), 401

    data = request.get_json(silent=True) or {}
    sid = data.get("session_id")
    q_obj = data.get("question") or {}
    qid = q_obj.get("id")
    user_choice = data.get("choice_index")

    if not sid or qid is None or user_choice is None:
        return jsonify({"error": "Missing fields"}), 400

    st = _quiz_get(sid)
    if not st:
        return jsonify({"error": "Session not found"}), 404

    server_q = (st.get("qmap") or {}).get(qid)
    if not server_q:
        return jsonify({"error": "Question not found"}), 404

    # Mark & score
    answer_index = int(server_q["answer_index"])
    try:
        user_choice = int(user_choice)
    except Exception:
        return jsonify({"error": "Invalid choice_index"}), 400

    correct = (user_choice == answer_index)

    try:
        explanation = _explain(
            server_q["text"],
            server_q["choices"],
            answer_index,
            user_choice,
            correct,
            server_q.get("rationale", "")
        ) or ""
    except Exception:
        explanation = server_q.get("rationale", "") or ""

    if correct:
        st["score"] += 1
        st["streak"] += 1
    else:
        st["streak"] = 0

    # Save attempt
    st.setdefault("history", []).append({
        "q": server_q["text"],
        "choices": server_q["choices"],
        "answer_index": answer_index,
        "user_choice": user_choice,
        "correct": correct,
        "explanation": explanation,
    })

    # Next question or finish
    finished = st["asked"] >= st["max_q"]
    next_payload = None
    if not finished:
        ndiff = _next_difficulty(server_q.get("difficulty", "easy"), correct)
        st["difficulty"] = ndiff

        avoid = list(st.get("used", []))
        nxt = None
        for _ in range(10):  
            candidate = _generate_question(st["topic"], ndiff, avoid=avoid)
            if candidate and candidate.get("text") not in avoid:
                nxt = candidate
                break

        if nxt:
            st["asked"] += 1
            next_payload = _make_q_payload(st, nxt)
        else:
            finished = True

    session.modified = True  

    return jsonify({
        "correct": correct,
        "explanation": explanation,
        "score": st["score"],
        "streak": st["streak"],
        "finished": finished,
        "correct_index": answer_index,
        "next": next_payload
    })

@app.post("/quiz-ai/finish")
def quiz_ai_finish():
    if not _auth_ok():
        return jsonify({"error": "Please log in first."}), 401
    data = request.get_json(silent=True) or {}
    sid = data.get("session_id")
    st = _quiz_get(sid)
    if not st:
        return jsonify({"error": "Session not found"}), 404
    total = max(1, st["asked"])
    pct = round(100 * st["score"] / total)
    return jsonify({
        "score": st["score"], "total": total, "percent": pct, "topic": st["topic"],
        "mastery_hint": (
            "Strong grasp—try advanced myths next." if pct >= 80 else
            "Good progress—review diagnosis basics." if pct >= 60 else
            "Keep learning—start with easy lifestyle questions."
        ) + " This is not medical advice."
    })

# [F] DIAGNOSTICS
# ------------------------------------------------------------
@app.get("/quiz-ai/whoami")
def whoami():
    return jsonify({
        "logged_in": is_logged_in(),
        "user": session.get("user"),
        "public_mode": QUIZ_PUBLIC
    })

@app.get("/__diag")
def diag():
    routes = sorted([str(r) for r in app.url_map.iter_rules()], key=lambda s: s)
    quiz_template_path = os.path.join(app.template_folder or "templates", "quiz.html")
    return {
        "logged_in": "user" in session,
        "routes": routes,
        "template_folder": app.template_folder,
        "quiz_html_exists": os.path.exists(quiz_template_path),
        "quiz_html_abspath": os.path.abspath(quiz_template_path),
        "groq_enabled_client": bool(_groq_client and _USE_GROQ_CLIENT),
        "chatbot_groq": CHATBOT_GROQ,
        "quiz_groq": QUIZ_GROQ,
        "quiz_public": QUIZ_PUBLIC
    }

# ---- MAIN
if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", 5000))
    debug = bool(int(os.environ.get("FLASK_DEBUG", "1")))
    app.run(host=host, port=port, debug=debug)
