"""
Week 13 (Part 1) - Generate Synthetic Titanic-Pattern Data

Creates titanic_passengers.csv with 700 made-up passengers following
the well-known Titanic survival pattern (women, children and
first-class passengers were more likely to survive). Categories are
drawn with random.choices() using weights; the seed is fixed at 31.

This is SYNTHETIC data. It is not the Kaggle Titanic dataset and does
not describe real passengers. A few age/fare cells are left empty so
the modelling program can practise imputation.

Run:
    python lab13_create_passengers.py
"""

import csv
import os
import random

SEED = 31
ROW_COUNT = 700
OUTPUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "titanic_passengers.csv")


def clamp(value, low, high):
    return max(low, min(high, value))


def make_passenger(rng, passenger_id):
    pclass = rng.choices([1, 2, 3], weights=[25, 25, 50])[0]
    sex = rng.choices(["female", "male"], weights=[48, 52])[0]
    age = round(clamp(rng.gauss(32, 14), 1, 75), 1)
    sibsp = rng.choices([0, 1, 2, 3], weights=[65, 22, 9, 4])[0]
    parch = rng.choices([0, 1, 2], weights=[72, 20, 8])[0]
    base_fare = {1: 85, 2: 22, 3: 11}[pclass]
    fare = round(clamp(rng.gauss(base_fare, base_fare * 0.45), 4, 260), 2)
    embarked = rng.choices(["S", "C", "Q"], weights=[70, 20, 10])[0]

    # Survival chance follows the historical pattern.
    chance = 0.32
    if sex == "female":
        chance += 0.38
    if age < 12:
        chance += 0.18
    chance += {1: 0.20, 2: 0.05, 3: -0.10}[pclass]
    if sibsp + parch >= 4:
        chance -= 0.12
    survived = 1 if rng.random() < clamp(chance, 0.03, 0.95) else 0

    row = {
        "passenger_id": passenger_id,
        "pclass": pclass,
        "sex": sex,
        "age": age,
        "sibsp": sibsp,
        "parch": parch,
        "fare": fare,
        "embarked": embarked,
        "survived": survived,
    }
    if rng.random() < 0.04:
        row["age"] = ""
    if rng.random() < 0.02:
        row["fare"] = ""
    return row


def main():
    rng = random.Random(SEED)
    rows = [make_passenger(rng, i + 1) for i in range(ROW_COUNT)]
    fieldnames = list(rows[0].keys())
    with open(OUTPUT_FILE, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    survivors = sum(row["survived"] for row in rows)
    print("Synthetic Titanic-pattern data written to", OUTPUT_FILE)
    print("Rows:", len(rows), "| Survivors:", survivors,
          "(%.1f%%)" % (100 * survivors / len(rows)))
    print("First row:", rows[0])


if __name__ == "__main__":
    main()
