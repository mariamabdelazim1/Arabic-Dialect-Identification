from pathlib import Path
import json
import re
import runpy
import threading
import unicodedata
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT / "models"


COUNTRIES = {
    "AE": "United Arab Emirates",
    "BH": "Bahrain",
    "DZ": "Algeria",
    "EG": "Egypt",
    "IQ": "Iraq",
    "JO": "Jordan",
    "KW": "Kuwait",
    "LB": "Lebanon",
    "LY": "Libya",
    "MA": "Morocco",
    "OM": "Oman",
    "PL": "Palestine",
    "QA": "Qatar",
    "SA": "Saudi Arabia",
    "SD": "Sudan",
    "SY": "Syria",
    "TN": "Tunisia",
    "YE": "Yemen"
}


ARABIC = {
    "AE": "الإمارات",
    "BH": "البحرين",
    "DZ": "الجزائر",
    "EG": "مصر",
    "IQ": "العراق",
    "JO": "الأردن",
    "KW": "الكويت",
    "LB": "لبنان",
    "LY": "ليبيا",
    "MA": "المغرب",
    "OM": "عمان",
    "PL": "فلسطين",
    "QA": "قطر",
    "SA": "السعودية",
    "SD": "السودان",
    "SY": "سوريا",
    "TN": "تونس",
    "YE": "اليمن"
}


MODELS = {
    "Model 1 - Word + Character SVM": "model1",
    "Model 2 - CNN + BiLSTM": "model2",
    "Model 3 - MARBERT": "model3",
    "Model 4 - Ensemble": "model4"
}


ARCHIVES = {
    "model1": "topic9_model1_word_char.zip",
    "model2": "topic9_model2_hybrid.zip",
    "model3": "topic9_model3_multipooling.zip",
    "model4": "experiment3_predictor.zip"
}


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


# ==================================================
# ARABIC PREPROCESSING
# ==================================================

def clean_text(text):

    text = unicodedata.normalize("NFKC", text)

    text = re.sub(
        r"https?://\S+|www\.\S+|@[A-Za-z0-9_]+",
        " ",
        text,
        flags=re.I
    )

    text = re.sub(
        r"[\u0610-\u061a\u064b-\u065f\u0670"
        r"\u06d6-\u06dc\u06df-\u06e4"
        r"\u06e7\u06e8\u06ea-\u06ed\u0640]",
        "",
        text
    )

    text = text.translate(str.maketrans({
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ی": "ي",
        "ة": "ه"
    }))

    return " ".join(
        re.findall(r"[^\W_]+", text)
    )


# ==================================================
# TOP 3 PREDICTIONS
# ==================================================

def top_predictions(labels, scores):

    labels = [str(label) for label in labels]

    scores = np.asarray(scores).reshape(-1)

    if (
        len(labels) != 18
        or set(labels) != set(COUNTRIES)
        or len(scores) != 18
        or not np.isfinite(scores).all()
    ):
        raise ValueError(
            "Invalid model labels or prediction scores."
        )

    indices = np.argsort(scores)[::-1][:3]

    return [
        (labels[i], float(scores[i]))
        for i in indices
    ]


# ==================================================
# MODEL LOADING
# ==================================================

class Predictor:

    def __init__(self, model_id):

        self.model_id = model_id

        self.path = MODEL_ROOT / model_id

        self.lock = threading.Lock()

        if not self.path.is_dir():

            raise FileNotFoundError(
                f"Extract {ARCHIVES[model_id]} into "
                f"models/{model_id}/"
            )

        # ------------------------------------------
        # MODEL 1 - SVM
        # ------------------------------------------

        if model_id == "model1":

            import joblib

            self.model = joblib.load(
                self.path /
                "word_char_tfidf_svm.joblib"
            )

            self.labels = list(
                self.model.classes_
            )

        # ------------------------------------------
        # MODEL 2 - CNN + BILSTM
        # ------------------------------------------

        elif model_id == "model2":

            import tensorflow as tf

            self.config = read_json(
                self.path / "config.json"
            )

            self.vocab = read_json(
                self.path / "vocabulary.json"
            )

            self.chars = read_json(
                self.path / "char_vocabulary.json"
            )

            self.labels = self.config["labels"]

            with tf.device("/CPU:0"):

                self.model = tf.keras.models.load_model(
                    self.path / "hybrid.keras",
                    compile=False
                )

        # ------------------------------------------
        # MODEL 3 - MARBERT
        # ------------------------------------------

        elif model_id == "model3":

            import torch
            from transformers import AutoTokenizer

            self.torch = torch

            self.device = "cpu"

            self.config = read_json(
                self.path / "run_config.json"
            )

            self.prepare = runpy.run_path(
                str(self.path / "preprocess.py")
            )["prepare"]

            classifier = runpy.run_path(
                str(self.path / "pool_model.py")
            )["PoolClassifier"]

            self.model = classifier.load_local(
                self.path / "marbert"
            ).to(self.device).eval()

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.path / "marbert",
                local_files_only=True
            )

            self.labels = [
                self.model.config.id2label[i]
                for i in range(18)
            ]

            if self.labels != self.config["label_order"]:

                raise ValueError(
                    "MARBERT label order mismatch."
                )

        # ------------------------------------------
        # MODEL 4 - ENSEMBLE
        # ------------------------------------------

        elif model_id == "model4":

            loader = runpy.run_path(
                str(self.path / "predict.py")
            )["load"]

            self.model = loader(
                self.path,
                device="cpu"
            )

        else:

            raise ValueError("Unknown model.")


    # ==============================================
    # PREDICTION
    # ==============================================

    def predict(self, text):

        with self.lock:

            text = text.strip()

            cleaned = clean_text(text)

            if not cleaned:

                raise ValueError(
                    "Please enter valid text."
                )

            # --------------------------------------
            # MODEL 1 PREDICTION
            # --------------------------------------

            if self.model_id == "model1":

                scores = self.model.decision_function(
                    [cleaned]
                )[0]

                top = top_predictions(
                    self.labels,
                    scores
                )

                return top, "Decision score"

            # --------------------------------------
            # MODEL 2 PREDICTION
            # --------------------------------------

            elif self.model_id == "model2":

                cfg = self.config

                words = cleaned.split()[
                    :cfg["max_len"]
                ]

                joined = " ".join(words)[
                    :cfg["char_len"]
                ]

                x = np.zeros(
                    (1, cfg["max_len"]),
                    dtype=np.int32
                )

                z = np.zeros(
                    (1, cfg["char_len"]),
                    dtype=np.int32
                )

                x[0, :len(words)] = [
                    self.vocab.get(
                        w,
                        cfg["unknown_id"]
                    )
                    for w in words
                ]

                z[0, :len(joined)] = [
                    self.chars.get(
                        c,
                        cfg["unknown_id"]
                    )
                    for c in joined
                ]

                scores = self.model(
                    [x, z],
                    training=False
                ).numpy()[0]

                return top_predictions(
                    self.labels,
                    scores
                ), "Probability"

            # --------------------------------------
            # MODEL 3 PREDICTION
            # --------------------------------------

            elif self.model_id == "model3":

                inputs = self.tokenizer(
                    self.prepare(text),
                    truncation=True,
                    max_length=self.config["max_len"],
                    return_tensors="pt"
                ).to(self.device)

                with self.torch.inference_mode():

                    logits = self.model(
                        **inputs
                    ).logits

                    scores = self.torch.softmax(
                        logits.float(),
                        dim=-1
                    )[0].cpu().numpy()

                return top_predictions(
                    self.labels,
                    scores
                ), "Probability"

            # --------------------------------------
            # MODEL 4 PREDICTION
            # --------------------------------------

            elif self.model_id == "model4":

                scores = self.model(text)[0]

                return top_predictions(
                    list(scores.keys()),
                    list(scores.values())
                ), "Probability"

            raise ValueError("Unknown model.")