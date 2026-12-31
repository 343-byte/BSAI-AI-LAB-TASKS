"""
Week 12 (Part 1) - Flask Marks Predictor (HTML Form)

A small web app around the Week 11 model (marks_model.pkl). Opening
the home page shows an HTML form; submitting it (POST) validates the
entries and shows a result page with the predicted final marks.
Invalid entries are shown as messages on the form page itself.

Run:
    python lab12_marks_webapp.py
    then open http://127.0.0.1:5000 in a browser
"""

import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(HERE, "marks_model.pkl")

app = Flask(__name__)

DEPARTMENTS = ["Computer Science", "Artificial Intelligence",
               "Business Administration", "Mathematics"]
GENDERS = ["Female", "Male"]
# field name -> (label, minimum, maximum)
NUMBER_FIELDS = {
    "study_hours": ("Study hours per day", 0, 16),
    "attendance_percent": ("Attendance (%)", 0, 100),
    "previous_marks": ("Previous marks (out of 100)", 0, 100),
    "sleep_hours": ("Sleep hours per night", 0, 14),
}

FORM_PAGE = """
<!doctype html>
<html><head><title>Marks Predictor</title></head><body>
<h1>Predict Final Marks</h1>
{% if errors %}
  <p><strong>Please fix the following:</strong></p>
  <ul>{% for error in errors %}<li>{{ error }}</li>{% endfor %}</ul>
{% endif %}
<form method="post" action="/predict">
  {% for field, (label, low, high) in number_fields.items() %}
    <p><label>{{ label }}:
      <input type="text" name="{{ field }}"
             value="{{ values.get(field, '') }}">
    </label> ({{ low }}-{{ high }})</p>
  {% endfor %}
  <p><label>Gender:
    <select name="gender">
      {% for gender in genders %}
        <option {% if values.get('gender') == gender %}selected{% endif %}>
          {{ gender }}</option>
      {% endfor %}
    </select></label></p>
  <p><label>Department:
    <select name="department">
      {% for department in departments %}
        <option {% if values.get('department') == department %}selected{% endif %}>
          {{ department }}</option>
      {% endfor %}
    </select></label></p>
  <p><button type="submit">Predict</button></p>
</form>
</body></html>
"""

RESULT_PAGE = """
<!doctype html>
<html><head><title>Prediction Result</title></head><body>
<h1>Predicted Final Marks</h1>
<p>Based on the details entered, the predicted final marks are
<strong>{{ marks }}</strong> out of 100.</p>
<p><a href="/">Make another prediction</a></p>
</body></html>
"""


def load_model():
    if not os.path.exists(MODEL_FILE):
        return None
    with open(MODEL_FILE, "rb") as handle:
        return pickle.load(handle)


MODEL = load_model()


def validate_form(form):
    """Return (clean_values, error_messages) for a submitted form."""
    values, errors = {}, []
    for field, (label, low, high) in NUMBER_FIELDS.items():
        raw = (form.get(field) or "").strip()
        if not raw:
            errors.append(label + " is required.")
            continue
        try:
            number = float(raw)
        except ValueError:
            errors.append(label + " must be a number.")
            continue
        if not low <= number <= high:
            errors.append("%s must be between %s and %s."
                          % (label, low, high))
            continue
        values[field] = number
    gender = form.get("gender", "")
    if gender not in GENDERS:
        errors.append("Please choose a gender.")
    else:
        values["gender"] = gender
    department = form.get("department", "")
    if department not in DEPARTMENTS:
        errors.append("Please choose a department.")
    else:
        values["department"] = department
    return values, errors


def show_form(errors=None, values=None, status=200):
    return render_template_string(
        FORM_PAGE, errors=errors or [], values=values or {},
        number_fields=NUMBER_FIELDS, genders=GENDERS,
        departments=DEPARTMENTS), status


@app.route("/", methods=["GET"])
def home():
    return show_form()


@app.route("/predict", methods=["POST"])
def predict():
    if MODEL is None:
        return ("Model file marks_model.pkl is missing. "
                "Run the Week 11 program first.", 500)
    values, errors = validate_form(request.form)
    if errors:
        # Show the form again with the messages and the typed values.
        return show_form(errors, dict(request.form), status=400)
    row = pd.DataFrame([values])
    marks = float(MODEL.predict(row)[0])
    marks = max(0.0, min(100.0, marks))
    return render_template_string(RESULT_PAGE, marks=round(marks, 1))


if __name__ == "__main__":
    app.run(debug=True)
