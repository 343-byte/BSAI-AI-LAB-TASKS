"""
Week 13 (Part 4) - Checks for the Survival Predictor

Uses Flask's test client, so no browser or running server is needed.
Note: this verifies the routes, form handling and validation, but it
is not a substitute for opening the app in a real browser.

Run:
    python lab13_check_webapp.py
"""

import sys

from lab13_survival_webapp import app

VALID_FORM = {
    "pclass": "1",
    "sex": "female",
    "age": "28",
    "fare": "90",
    "sibsp": "0",
    "parch": "0",
    "embarked": "S",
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
                         and b"Would This Passenger Survive?"
                         in response.data))

    response = client.post("/predict", data=VALID_FORM)
    results.append(check("valid form returns a prediction",
                         response.status_code == 200
                         and b"survival probability" in response.data))

    bad = dict(VALID_FORM, age="")
    response = client.post("/predict", data=bad)
    results.append(check("empty age shows a validation message",
                         response.status_code == 400
                         and b"Age is required" in response.data))

    bad = dict(VALID_FORM, fare="free")
    response = client.post("/predict", data=bad)
    results.append(check("non-numeric fare is rejected",
                         response.status_code == 400
                         and b"must be a number" in response.data))

    bad = dict(VALID_FORM, age="250")
    response = client.post("/predict", data=bad)
    results.append(check("out-of-range age is rejected",
                         response.status_code == 400
                         and b"must be between" in response.data))

    bad = dict(VALID_FORM, pclass="9")
    response = client.post("/predict", data=bad)
    results.append(check("invalid passenger class is rejected",
                         response.status_code == 400))

    bad = dict(VALID_FORM, embarked="X")
    response = client.post("/predict", data=bad)
    results.append(check("invalid embarkation port is rejected",
                         response.status_code == 400
                         and b"embarkation port" in response.data))

    response = client.get("/predict")
    results.append(check("GET on /predict is not allowed",
                         response.status_code == 405))

    print("\n%d/%d checks passed" % (sum(results), len(results)))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
