from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


MODEL_FILE = "zaykwet_match_model.joblib"


class MatcherLearner:

    def __init__(self, db_path: str, model_path: str = MODEL_FILE):
        self.db_path = db_path
        self.model_path = model_path

    def training_rows(self):

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT
                comment_text,
                code,
                status,
                confidence
            FROM orders
            WHERE status='confirmed'
              AND code IS NOT NULL
        """).fetchall()

        conn.close()
        return rows

    def train(self):

        rows = self.training_rows()

        if len(rows) < 20:
            return False

        X = []
        y = []

        for r in rows:
            X.append(r["comment_text"])
            y.append(r["code"])

        model = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 4)
                )
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    multi_class="multinomial"
                )
            )
        ])

        model.fit(X, y)

        joblib.dump(model, self.model_path)

        return True

    def predict(self, comment_text: str):

        p = Path(self.model_path)

        if not p.exists():
            return None

        model = joblib.load(p)

        probs = model.predict_proba([comment_text])[0]

        idx = int(np.argmax(probs))

        return {
            "code": model.classes_[idx],
            "confidence": float(probs[idx])
        }