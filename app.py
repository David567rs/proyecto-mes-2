import logging
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request


app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modelo_arr_delay_nyc_flights.joblib"

model = joblib.load(MODEL_PATH)
app.logger.info("Modelo NYC Flights cargado correctamente.")

MODEL_R2 = "0.8377"
CV_R2 = "0.8392"
REFERENCE_MAE = 13.2218
DISPLAY_MULTIPLIER = -1

FEATURE_NAMES = ["dep_delay", "month", "day", "carrier", "dest", "distance"]

FIELD_GROUPS = [
    {
        "title": "Salida",
        "fields": [
            {
                "name": "dep_delay",
                "label": "Retraso de salida",
                "type": "float",
                "min": -80,
                "max": 1500,
                "step": 0.1,
                "suffix": "min",
                "default": 8.0,
            },
            {
                "name": "month",
                "label": "Mes",
                "type": "int",
                "min": 1,
                "max": 12,
                "step": 1,
                "suffix": "",
                "default": 7,
            },
            {
                "name": "day",
                "label": "Dia",
                "type": "int",
                "min": 1,
                "max": 31,
                "step": 1,
                "suffix": "",
                "default": 15,
            },
        ],
    },
    {
        "title": "Ruta",
        "fields": [
            {
                "name": "carrier",
                "label": "Aero linea",
                "type": "choice",
                "options": [],
                "default": "B6",
            },
            {
                "name": "dest",
                "label": "Destino",
                "type": "choice",
                "options": [],
                "default": "LAX",
            },
            {
                "name": "distance",
                "label": "Distancia",
                "type": "float",
                "min": 17,
                "max": 5000,
                "step": 1,
                "suffix": "mi",
                "default": 2475,
            },
        ],
    },
]


def load_model_categories():
    preprocessor = model.named_steps["preprocesamiento"]
    encoder = preprocessor.named_transformers_["cat"]
    carrier_options = list(encoder.categories_[0])
    dest_options = list(encoder.categories_[1])
    return carrier_options, dest_options


CARRIER_OPTIONS, DEST_OPTIONS = load_model_categories()

for group in FIELD_GROUPS:
    for field in group["fields"]:
        if field["name"] == "carrier":
            field["options"] = CARRIER_OPTIONS
        if field["name"] == "dest":
            field["options"] = DEST_OPTIONS

FIELDS = [field for group in FIELD_GROUPS for field in group["fields"]]
DEFAULT_VALUES = {field["name"]: field["default"] for field in FIELDS}


def format_minutes(value):
    return f"{value:.2f} min"


def describe_delay(value):
    if value <= -5:
        return "Llegada adelantada"
    if value < 15:
        return "Llegada casi puntual"
    if value < 60:
        return "Retraso moderado"
    return "Retraso alto"


def parse_field(field, raw_value):
    name = field["name"]

    if raw_value is None or raw_value == "":
        raise ValueError(f"{name} es obligatorio.")

    if field["type"] == "choice":
        value = str(raw_value).strip().upper()
        if value not in field["options"]:
            raise ValueError(f"{name} debe ser una opcion valida.")
        return value

    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} debe ser numerico.") from exc

    if value < field["min"] or value > field["max"]:
        raise ValueError(f"{name} debe estar entre {field['min']} y {field['max']}.")

    if field["type"] == "int":
        value = int(round(value))

    return value


def validate_payload(source):
    values = {}
    errors = {}

    for field in FIELDS:
        name = field["name"]
        try:
            values[name] = parse_field(field, source.get(name))
        except ValueError as exc:
            errors[name] = str(exc)

    return values, errors


def predict_delay(values):
    data = pd.DataFrame([values], columns=FEATURE_NAMES)
    prediction = model.predict(data)[0]
    return float(prediction)


def build_prediction(values):
    model_prediction = predict_delay(values)
    display_prediction = model_prediction * DISPLAY_MULTIPLIER
    return {
        "raw": display_prediction,
        "model_raw": model_prediction,
        "formatted": format_minutes(display_prediction),
        "range_low": format_minutes(display_prediction - REFERENCE_MAE),
        "range_high": format_minutes(display_prediction + REFERENCE_MAE),
        "status": describe_delay(display_prediction),
        "route": f"NYC -> {values['dest']}",
        "carrier": values["carrier"],
    }


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    errors = {}
    form_values = DEFAULT_VALUES.copy()

    if request.method == "POST":
        values, errors = validate_payload(request.form)
        form_values.update(request.form.to_dict())

        if not errors:
            prediction = build_prediction(values)
            form_values.update(values)

    return render_template(
        "index.html",
        field_groups=FIELD_GROUPS,
        form_values=form_values,
        prediction=prediction,
        errors=errors,
        model_r2=MODEL_R2,
        cv_r2=CV_R2,
    )


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True) or {}
    values, errors = validate_payload(payload)

    if errors:
        return jsonify({"ok": False, "errors": errors}), 400

    prediction = build_prediction(values)
    return jsonify(
        {
            "ok": True,
            "prediction_minutes": round(prediction["raw"], 2),
            "model_prediction_minutes": round(prediction["model_raw"], 2),
            "prediction_formatted": prediction["formatted"],
            "status": prediction["status"],
            "range_low": prediction["range_low"],
            "range_high": prediction["range_high"],
        }
    )


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": "nyc-flights-arr-delay"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5001)), debug=False)
