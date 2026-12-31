"""
Week 13 (Part 3) - Flask Survival Predictor (HTML Form)

Serves the model saved by lab13_survival_models.py (titanic_model.pkl) through
an HTML form. The visitor enters passenger details; the app derives
family_size and is_alone exactly as the training program did, then
shows a result page with the prediction and its probability.
Invalid entries are reported as messages on the form page.

Run:
    python lab13_survival_webapp.py
    then open http://127.0.0.1:5000 in a browser
"""

import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(HERE, "titanic_model.pkl")

app = Flask(__name__)

FORM_PAGE = """
<!doctype html>
<html><head><title>Titanic Survival Predictor</title></head><body>
<h1>Would This Passenger Survive?</h1>
<p>Trained on synthetic Titanic-pattern data (not real passengers).</p>
{% if errors %}
  <p><strong>Please fix the following:</strong></p>
  <ul>{% for error in errors %}<li>{{ error }}</li>{% endfor %}</ul>
{% endif %}
<form method="post" action="/predict">
  <p><label>Passenger class:
    <select name="pclass">
      {% for value in [1, 2, 3] %}
        <option value="{{ value }}"
          {% if values.get('pclass') == value|string %}selected{% endif %}>
          Class {{ value }}</option>
      {% endfor %}
    </select></label></p>
  <p><label>Sex:
    <select name="sex">
      {% for value in ['female', 'male'] %}
        <option {% if values.get('sex') == value %}selected{% endif %}>
          {{ value }}</option>
      {% endfor %}
    </select></label></p>
  <p><label>Age: <input type="text" name="age"
        value="{{ values.get('age', '') }}"></label> (0-100)</p>
  <p><label>Fare paid: <input type="text" name="fare"
        value="{{ values.get('fare', '') }}"></label> (0-600)</p>
  <p><label>Siblings/spouse aboard:
    <input type="text" name="sibsp"
        value="{{ values.get('sibsp', '0') }}"></label> (0-10)</p>
  <p><label>Parents/children aboard:
    <input type="text" name="parch"
        value="{{ values.get('parch', '0') }}"></label> (0-10)</p>
  <p><label>Embarked at:
    <select name="embarked">
      {% for value in ['S', 'C', 'Q'] %}
        <option {% if values.get('embarked') == value %}selected{% endif %}>
          {{ value }}</option>
      {% endfor %}
    </select></label></p>
  <p><button type="submit">Predict</button></p>
</form>
</body></html>
"""

RESULT_PAGE = """
<!doctype html>
<html><head><title>Prediction Result</title></head><body>
<h1>Prediction</h1>
<p>This passenger would <strong>{{ outcome }}</strong>
   (estimated survival probability: {{ probability }}%).</p>
<p><a href="/">Try another passenger</a></p>
</body></html>
"""


def load_model():
    if not os.path.exists(MODEL_FILE):
        return None
    with open(MODEL_FILE, "rb") as handle:
        return pickle.load(handle)


MODEL = load_model()


def read_number(form, field, label, low, high, errors, whole=False):
    raw = (form.get(field) or "").strip()
    if not raw:
        errors.append(label + " is required.")
        return None
    try:
        value = int(raw) if whole else float(raw)
    except ValueError:
        errors.append(label + " must be a number.")
        return None
    if not low <= value <= high:
        errors.append("%s must be between %s and %s." % (label, low, high))
        return None
    return value


def validate_form(form):
    """Return (model_row_dict, error_messages)."""
    errors = []
    pclass = read_number(form, "pclass", "Passenger class", 1, 3,
                         errors, whole=True)
    age = read_number(form, "age", "Age", 0, 100, errors)
    fare = read_number(form, "fare", "Fare", 0, 600, errors)
    sibsp = read_number(form, "sibsp", "Siblings/spouse aboard", 0, 10,
                        errors, whole=True)
    parch = read_number(form, "parch", "Parents/children aboard", 0, 10,
                        errors, whole=True)
    sex = form.get("sex", "")
    if sex not in ("female", "male"):
        errors.append("Please choose a sex.")
    embarked = form.get("embarked", "")
    if embarked not in ("S", "C", "Q"):
        errors.append("Please choose an embarkation port.")
    if errors:
        return None, errors
    family_size = sibsp + parch + 1
    row = {
        "pclass": pclass,
        "age": age,
        "fare": fare,
        "family_size": family_size,
        "is_alone": 1 if family_size == 1 else 0,
        "sex": sex,
        "embarked": embarked,
    }
    return row, errors


def show_form(errors=None, values=None, status=200):
    return render_template_string(FORM_PAGE, errors=errors or [],
                                  values=values or {}), status


@app.route("/", methods=["GET"])
def home():
    return show_form()


@app.route("/predict", methods=["POST"])
def predict():
    if MODEL is None:
        return ("Model file titanic_model.pkl is missing. "
                "Run lab13_survival_models.py first.", 500)
    row, errors = validate_form(request.form)
    if errors:
        return show_form(errors, dict(request.form), status=400)
    frame = pd.DataFrame([row])
    survived = int(MODEL.predict(frame)[0])
    probability = float(MODEL.predict_proba(frame)[0][1]) * 100
    outcome = "survive" if survived else "not survive"
    return render_template_string(RESULT_PAGE, outcome=outcome,
                                  probability=round(probability, 1))


if __name__ == "__main__":
    app.run(debug=True)
