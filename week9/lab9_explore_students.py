"""
Week 09 (Part 2) - Explore the Student Dataset with pandas

Loads student_performance.csv (created by lab9_create_students.py) and explores
it, emphasising value_counts() for categories and grouped means with
groupby(). The dataset is synthetic.

Run:
    python lab9_create_students.py   (first, if the CSV does not exist yet)
    python lab9_explore_students.py
"""

import os
import sys

import pandas as pd

CSV_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "student_performance.csv")


def main():
    if not os.path.exists(CSV_FILE):
        print("student_performance.csv not found. "
              "Run lab9_create_students.py first.")
        sys.exit(1)
    data = pd.read_csv(CSV_FILE)

    print("Shape (rows, columns):", data.shape)
    print("\nFirst five rows:")
    print(data.head().to_string(index=False))
    print("\nColumn types:")
    print(data.dtypes.to_string())
    print("\nMissing values per column:")
    print(data.isna().sum().to_string())

    print("\nStudents per department (value_counts):")
    print(data["department"].value_counts().to_string())
    print("\nStudents per gender (value_counts):")
    print(data["gender"].value_counts().to_string())

    print("\nNumeric summary:")
    print(data.describe().round(2).to_string())

    print("\nAverage final marks by department (grouped mean):")
    print(data.groupby("department")["final_marks"].mean()
          .round(2).to_string())
    print("\nAverage final marks and attendance by gender:")
    print(data.groupby("gender")[["final_marks", "attendance_percent"]]
          .mean().round(2).to_string())

    # Group students into study bands and compare their average marks.
    bands = pd.cut(data["study_hours"], bins=[0, 3, 6, 10],
                   labels=["up to 3h", "3-6h", "over 6h"])
    print("\nAverage final marks by daily study band:")
    print(data.groupby(bands, observed=True)["final_marks"].agg(
        ["count", "mean"]).round(2).to_string())

    print("\nCorrelation with final_marks:")
    numeric = data.select_dtypes(include="number")
    print(numeric.corr()["final_marks"].round(3).to_string())


if __name__ == "__main__":
    main()
