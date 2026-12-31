"""
Week 12 (Part 2) - Checks for the Marks Predictor

Uses Flask's test client, so no browser or running server is needed.
Note: this verifies the routes, form handling and validation, but it
is not a substitute for opening the app in a real browser.

Run:
    python lab12_check_webapp.py
"""

import sys

from lab12_marks_webapp import app

VALID_FORM = {
    "study_hours": "6",
    "attendance_percent": "90",
    "previous_marks": "75",
    "sleep_hours": "7.5",
    "gender": "Female",
    "department": "Artificial Intelligence",
}


def check(name, condition):
    print(("PASS" if condition else "FAIL"), "-", name)
    return bool(condition)


def main():
    client = app.test_client()
    results = []

    response = client.get("/")
    results.append(check("home page shows the form",
                         response.status_code == 200
                         and b"Predict Final Marks" in response.data))

    response = client.post("/predict", data=VALID_FORM)
    results.append(check("valid form returns a prediction",
                         response.status_code == 200
                         and b"Predicted Final Marks" in response.data))

    bad = dict(VALID_FORM, study_hours="")
    response = client.post("/predict", data=bad)
    results.append(check("empty field shows a validation message",
                         response.status_code == 400
                         and b"is required" in response.data))

    bad = dict(VALID_FORM, attendance_percent="abc")
    response = client.post("/predict", data=bad)
    results.append(check("non-numeric field is rejected",
                         response.status_code == 400
                         and b"must be a number" in response.data))

    bad = dict(VALID_FORM, previous_marks="150")
    response = client.post("/predict", data=bad)
    results.append(check("out-of-range field is rejected",
                         response.status_code == 400
                         and b"must be between" in response.data))

    bad = dict(VALID_FORM, department="Unknown Department")
    response = client.post("/predict", data=bad)
    results.append(check("unknown department is rejected",
                         response.status_code == 400
                         and b"choose a department" in response.data))

    response = client.get("/predict")
    results.append(check("GET on /predict is not allowed",
                         response.status_code == 405))

    print("\n%d/%d checks passed" % (sum(results), len(results)))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
