"""
Week 09 (Part 1) - Generate a Synthetic Student Dataset

Creates student_performance.csv with 450 made-up students. Values are
drawn with Python's random module: gauss() for bell-shaped values such
as marks and attendance, uniform() for study and sleep hours. The
seed is fixed (2026) so the file is identical on every run.

This data is SYNTHETIC - it does not describe real students. A few
cells are deliberately left empty so Week 10 can practise handling
missing values.

Run:
    python lab9_create_students.py
"""

import csv
import os
import random

SEED = 2026
ROW_COUNT = 450
OUTPUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "student_performance.csv")

DEPARTMENTS = ["Computer Science", "Artificial Intelligence",
               "Business Administration", "Mathematics"]
DEPARTMENT_WEIGHTS = [35, 30, 20, 15]
GENDERS = ["Female", "Male"]


def clamp(value, low, high):
    return max(low, min(high, value))


def make_student(rng, student_id):
    department = rng.choices(DEPARTMENTS, weights=DEPARTMENT_WEIGHTS)[0]
    gender = rng.choice(GENDERS)
    study_hours = round(rng.uniform(0.5, 9.0), 1)
    attendance = round(clamp(rng.gauss(78, 13), 35, 100), 1)
    previous_marks = round(clamp(rng.gauss(64, 14), 25, 98), 1)
    sleep_hours = round(rng.uniform(4.5, 9.5), 1)

    # Final marks grow with study, attendance and previous marks,
    # with random noise so the relationship is realistic, not exact.
    expected = (8 + 3.2 * study_hours + 0.28 * attendance
                + 0.38 * previous_marks + 0.8 * sleep_hours)
    final_marks = round(clamp(rng.gauss(expected, 6), 5, 100), 1)

    row = {
        "student_id": student_id,
        "gender": gender,
        "department": department,
        "study_hours": study_hours,
        "attendance_percent": attendance,
        "previous_marks": previous_marks,
        "sleep_hours": sleep_hours,
        "final_marks": final_marks,
    }
    # Leave about 3% of three columns empty (missing values for Week 10).
    for column in ("study_hours", "attendance_percent", "sleep_hours"):
        if rng.random() < 0.03:
            row[column] = ""
    return row


def main():
    rng = random.Random(SEED)
    rows = [make_student(rng, 1001 + i) for i in range(ROW_COUNT)]
    fieldnames = list(rows[0].keys())
    with open(OUTPUT_FILE, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    missing = sum(1 for row in rows for value in row.values()
                  if value == "")
    print("Synthetic dataset written to", OUTPUT_FILE)
    print("Rows:", len(rows), "| Columns:", len(fieldnames))
    print("Empty (missing) cells left for Week 10:", missing)
    print("First row:", rows[0])


if __name__ == "__main__":
    main()
