import logging
import os
import re
import sqlite3
import string
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, g, jsonify, render_template, request
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model.pkl"
FAKE_DATASET_PATH = BASE_DIR / "dataset" / "Fake.csv"
REAL_DATASET_PATH = BASE_DIR / "dataset" / "True.csv"
DB_PATH = BASE_DIR / "predictions.db"
DATASET_SOURCE_URL = "https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset"
APP_VERSION = "1.0.0"
MIN_INPUT_CHARS = 20
MAX_INPUT_CHARS = 50000


def preprocess_text(text: str) -> str:
    """Lowercase text, remove punctuation, remove stopwords."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    tokens = [word for word in text.split() if word not in ENGLISH_STOP_WORDS]
    return " ".join(tokens)


def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_db_connection()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                news_text TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def save_prediction(news_text: str, prediction: str, confidence: float) -> None:
    conn = get_db_connection()
    try:
        conn.execute(
            """
            INSERT INTO predictions (news_text, prediction, confidence, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (news_text, prediction, confidence, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
    finally:
        conn.close()


def get_prediction_history(limit: int = 50) -> list[dict]:
    conn = get_db_connection()
    try:
        rows = conn.execute(
            """
            SELECT news_text, prediction, confidence, created_at
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_dashboard_stats() -> dict:
    conn = get_db_connection()
    try:
        total_predictions = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        fake_predictions = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE prediction = 'FAKE'"
        ).fetchone()[0]
        real_predictions = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE prediction = 'REAL'"
        ).fetchone()[0]
        return {
            "total_predictions": total_predictions,
            "fake_predictions": fake_predictions,
            "real_predictions": real_predictions,
        }
    finally:
        conn.close()


def load_dataset_stats() -> dict:
    try:
        fake_df = pd.read_csv(FAKE_DATASET_PATH)
        real_df = pd.read_csv(REAL_DATASET_PATH)
        columns = sorted(set(fake_df.columns.tolist()) | set(real_df.columns.tolist()))
        fake_count = int(fake_df.shape[0])
        real_count = int(real_df.shape[0])
        return {
            "total_records": fake_count + real_count,
            "fake_count": fake_count,
            "real_count": real_count,
            "columns": columns,
            "source_url": DATASET_SOURCE_URL,
        }
    except Exception:  # pylint: disable=broad-except
        return {
            "total_records": 44898,
            "fake_count": 23481,
            "real_count": 21417,
            "columns": ["title", "text", "subject", "date"],
            "source_url": DATASET_SOURCE_URL,
        }


class ModelService:
    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.vectorizer = None
        self.model = None
        self.metadata = {}
        self.error = ""
        self.loaded_at = None
        self._lock = threading.Lock()

    def load(self) -> bool:
        with self._lock:
            try:
                if not self.model_path.exists():
                    raise FileNotFoundError(
                        "Trained model not found. Please run: python model/train_model.py"
                    )

                model_bundle = joblib.load(self.model_path)
                self.vectorizer = model_bundle["vectorizer"]
                self.model = model_bundle["model"]
                self.metadata = model_bundle.get("metadata", {})
                self.loaded_at = int(time.time())
                self.error = ""
                return True
            except Exception as exc:  # pylint: disable=broad-except
                self.vectorizer = None
                self.model = None
                self.metadata = {}
                self.error = str(exc)
                self.loaded_at = None
                return False

    @property
    def is_ready(self) -> bool:
        return self.vectorizer is not None and self.model is not None

    def predict(self, text: str) -> dict:
        cleaned = preprocess_text(text)
        if not cleaned:
            raise ValueError("Text became empty after preprocessing. Please enter richer content.")

        vectorized = self.vectorizer.transform([cleaned])
        predicted_label = int(self.model.predict(vectorized)[0])
        probabilities = self.model.predict_proba(vectorized)[0]
        result = "REAL" if predicted_label == 1 else "FAKE"
        confidence = float(max(probabilities) * 100)

        return {
            "result": result,
            "confidence": round(confidence, 2),
            "class_probabilities": {
                "FAKE": round(float(probabilities[0]) * 100, 2),
                "REAL": round(float(probabilities[1]) * 100, 2),
            },
            "model": {
                "version": APP_VERSION,
                "metadata": self.metadata,
            },
        }


def create_app() -> Flask:
    app = Flask(__name__)
    app.secret_key = os.getenv("FLASK_SECRET_KEY", "change-this-secret-key")
    app.config["JSON_SORT_KEYS"] = False
    app.config["APP_NAME"] = "fake-news-detector"
    app.config["APP_ENV"] = os.getenv("APP_ENV", "development")
    app.config["APP_VERSION"] = APP_VERSION

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logger = logging.getLogger("fake-news-detector")

    model_service = ModelService(MODEL_PATH)
    model_service.load()
    init_db()
    dataset_stats = load_dataset_stats()

    @app.before_request
    def add_request_context():
        g.request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        g.start_time = time.time()

    @app.after_request
    def add_response_headers(response):
        duration_ms = (time.time() - g.start_time) * 1000
        response.headers["X-Request-ID"] = g.request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        logger.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
            g.request_id,
            request.method,
            request.path,
            response.status_code,
            duration_ms,
        )
        return response

    @app.errorhandler(404)
    def not_found(_error):
        return jsonify({"error": "Not found", "request_id": g.get("request_id")}), 404

    @app.errorhandler(405)
    def method_not_allowed(_error):
        return jsonify({"error": "Method not allowed", "request_id": g.get("request_id")}), 405

    @app.errorhandler(Exception)
    def unhandled_error(error):  # pylint: disable=unused-argument
        logger.exception("Unhandled error request_id=%s", g.get("request_id"))
        return jsonify({"error": "Internal server error", "request_id": g.get("request_id")}), 500

    @app.route("/")
    def index():
        return render_template(
            "index.html",
            page_title="Home",
            model_ready=model_service.is_ready,
            model_error=model_service.error,
        )

    @app.route("/about")
    def about():
        return render_template("about.html", page_title="About")

    @app.route("/how-it-works")
    def how_it_works():
        return render_template("how_it_works.html", page_title="How It Works")

    @app.route("/dataset")
    def dataset():
        return render_template("dataset.html", page_title="Dataset", dataset_stats=dataset_stats)

    @app.route("/history")
    def history():
        records = get_prediction_history(limit=100)
        return render_template("history.html", page_title="Prediction History", records=records)

    @app.route("/dashboard")
    def dashboard():
        stats = get_dashboard_stats()
        return render_template(
            "dashboard.html",
            page_title="Dashboard",
            stats=stats,
            has_predictions=stats["total_predictions"] > 0,
        )

    @app.route("/contact", methods=["GET", "POST"])
    def contact():
        confirmation = None
        form_data = {"name": "", "email": "", "message": ""}
        if request.method == "POST":
            name = (request.form.get("name") or "").strip()
            email = (request.form.get("email") or "").strip()
            message = (request.form.get("message") or "").strip()
            form_data = {"name": name, "email": email, "message": message}
            if name and email and message:
                confirmation = f"Thank you {name}, your message has been received."
                form_data = {"name": "", "email": "", "message": ""}
            else:
                confirmation = "Please fill in all fields before submitting."
        return render_template(
            "contact.html",
            page_title="Contact",
            confirmation=confirmation,
            form_data=form_data,
        )

    @app.route("/healthz", methods=["GET"])
    def healthz():
        return jsonify(
            {
                "status": "ok",
                "service": app.config["APP_NAME"],
                "version": app.config["APP_VERSION"],
                "environment": app.config["APP_ENV"],
                "timestamp": int(time.time()),
            }
        )

    @app.route("/readyz", methods=["GET"])
    def readyz():
        if model_service.is_ready:
            return jsonify(
                {
                    "status": "ready",
                    "model_loaded": True,
                    "model_loaded_at": model_service.loaded_at,
                }
            )
        return jsonify({"status": "not_ready", "model_loaded": False, "error": model_service.error}), 503

    @app.route("/reload-model", methods=["POST"])
    def reload_model():
        if model_service.load():
            return jsonify({"status": "reloaded", "model_loaded": True})
        return jsonify({"status": "failed", "error": model_service.error}), 500

    @app.route("/api/predict", methods=["POST"])
    @app.route("/predict", methods=["POST"])
    def predict():
        if not model_service.is_ready:
            return jsonify({"error": f"Model unavailable: {model_service.error}"}), 503

        payload = request.get_json(silent=True) or {}
        news_text = (payload.get("news_text") or "").strip()

        if not news_text:
            return jsonify({"error": "news_text is required."}), 400
        if len(news_text) < MIN_INPUT_CHARS:
            return jsonify({"error": f"Please enter at least {MIN_INPUT_CHARS} characters of news text."}), 400
        if len(news_text) > MAX_INPUT_CHARS:
            return jsonify({"error": f"Input too long. Maximum allowed is {MAX_INPUT_CHARS} characters."}), 400

        result = model_service.predict(news_text)
        save_prediction(news_text, result["result"], result["confidence"])
        result["request_id"] = g.get("request_id")
        return jsonify(result)

    return app


app = create_app()


if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "1") == "1"
    app.run(debug=debug_mode, host="127.0.0.1", port=5000)
