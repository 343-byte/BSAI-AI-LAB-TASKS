"""
Week 08 - Campus Guide with Scored Matching, Timings and BFS Routes

Each office is stored as a small record (a dataclass). A question is
scored against every record: each matched keyword adds one point and
the highest-scoring office wins, so a question mentioning two topics
still gets the most relevant answer. The reply includes the office
timings, whether it is open at a given time, and the shortest walking
route from the Main Gate, found with breadth-first search.

Run:
    python lab8_office_finder.py "Where do I submit my scholarship form?"
    python lab8_office_finder.py --time 16:30 "library opening hours"
    python lab8_office_finder.py            (sample questions, then chat mode)
"""

import re
import sys
from collections import deque
from dataclasses import dataclass
from datetime import datetime


@dataclass
class Office:
    name: str
    building: str
    opens: int          # opening hour, 24-hour clock
    closes: int         # closing hour, 24-hour clock
    keywords: tuple
    service: str


OFFICES = [
    Office("Admissions Office", "Admin Block", 9, 17,
           ("admission", "admissions", "apply", "enrol", "enrollment",
            "form"),
           "New admissions, enrolment forms and prospectus queries."),
    Office("Scholarship Desk", "Admin Block", 9, 16,
           ("scholarship", "financial", "aid", "discount", "concession"),
           "Merit and need-based scholarship applications."),
    Office("Central Library", "Library Block", 8, 20,
           ("library", "book", "books", "borrow", "reading", "journal"),
           "Book issue/return and the reading hall."),
    Office("Examination Office", "Academic Block", 9, 17,
           ("exam", "examination", "datesheet", "result", "transcript",
            "degree"),
           "Date sheets, transcripts and degree verification."),
    Office("Accounts Office", "Admin Block", 9, 16,
           ("fee", "fees", "challan", "payment", "refund", "invoice"),
           "Fee challans, payments and refunds."),
    Office("IT Helpdesk", "Computer Block", 8, 18,
           ("wifi", "internet", "password", "portal", "lms", "email",
            "login"),
           "Portal/LMS passwords, Wi-Fi and student email accounts."),
    Office("Student Affairs", "Student Centre", 9, 17,
           ("society", "club", "event", "sports", "complaint", "id",
            "card"),
           "Societies, events and student ID cards."),
    Office("Medical Centre", "Student Centre", 8, 18,
           ("medical", "doctor", "sick", "ill", "first", "aid"),
           "First aid and a visiting doctor."),
    Office("Transport Office", "Main Gate", 7, 18,
           ("bus", "transport", "route", "van", "pickup"),
           "Bus routes, timings and transport cards."),
    Office("Cafeteria", "Student Centre", 8, 19,
           ("cafeteria", "food", "lunch", "eat", "snacks"),
           "Lunch and snacks during the teaching day."),
]

# Walking connections. Every office name also appears as a place.
CAMPUS_MAP = {
    "Main Gate": ["Transport Office", "Admin Block", "Student Centre"],
    "Transport Office": ["Main Gate"],
    "Admin Block": ["Main Gate", "Admissions Office",
                    "Scholarship Desk", "Accounts Office",
                    "Library Block"],
    "Admissions Office": ["Admin Block"],
    "Scholarship Desk": ["Admin Block"],
    "Accounts Office": ["Admin Block"],
    "Library Block": ["Admin Block", "Central Library",
                      "Academic Block"],
    "Central Library": ["Library Block"],
    "Academic Block": ["Library Block", "Examination Office",
                       "Computer Block"],
    "Examination Office": ["Academic Block"],
    "Computer Block": ["Academic Block", "IT Helpdesk"],
    "IT Helpdesk": ["Computer Block"],
    "Student Centre": ["Main Gate", "Student Affairs",
                       "Medical Centre", "Cafeteria"],
    "Student Affairs": ["Student Centre"],
    "Medical Centre": ["Student Centre"],
    "Cafeteria": ["Student Centre"],
}


def tokenise(question):
    return re.findall(r"[a-z']+", question.lower())


def score_offices(question):
    """Return [(score, office), ...] sorted best first."""
    tokens = set(tokenise(question))
    scored = []
    for office in OFFICES:
        score = sum(1 for word in office.keywords if word in tokens)
        scored.append((score, office))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored


def find_route(start, goal):
    """Iterative BFS; `previous` maps each visited place to its parent."""
    if start not in CAMPUS_MAP or goal not in CAMPUS_MAP:
        return None
    previous = {start: None}
    queue = deque([start])
    while queue:
        place = queue.popleft()
        if place == goal:
            break
        for neighbour in CAMPUS_MAP[place]:
            if neighbour not in previous:
                previous[neighbour] = place
                queue.append(neighbour)
    if goal not in previous:
        return None
    route = []
    place = goal
    while place is not None:
        route.append(place)
        place = previous[place]
    route.reverse()
    return route


def describe(office, hour):
    status = "open now" if office.opens <= hour < office.closes \
        else "closed at that time"
    lines = [
        office.name + " (" + office.building + ")",
        office.service,
        "Timings: %02d:00-%02d:00 (%s)" % (office.opens, office.closes,
                                           status),
    ]
    route = find_route("Main Gate", office.name)
    if route:
        lines.append("Route from Main Gate: " + " -> ".join(route))
    return "\n".join(lines)


def answer_question(question, hour=None):
    if hour is None:
        hour = datetime.now().hour
    if not tokenise(question):
        return "Please ask a question, for example: 'Where is the library?'"
    scored = score_offices(question)
    best_score, best_office = scored[0]
    if best_score == 0:
        names = ", ".join(office.name for office in OFFICES)
        return ("I could not match that to an office. "
                "I know about: " + names + ".")
    reply = describe(best_office, hour)
    # Mention a runner-up when the question touched a second topic.
    if len(scored) > 1 and scored[1][0] > 0:
        reply += "\nYou may also need: " + scored[1][1].name + "."
    return reply


def parse_time(text):
    """Turn '16:30' into the hour 16, or return None if invalid."""
    match = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", text.strip())
    return int(match.group(1)) if match else None


def main():
    args = sys.argv[1:]
    hour = None
    if args[:1] == ["--time"]:
        if len(args) < 3 or parse_time(args[1]) is None:
            print("Usage: python lab8_office_finder.py --time HH:MM \"question\"")
            return
        hour = parse_time(args[1])
        args = args[2:]
    if args:
        print(answer_question(" ".join(args), hour))
        return
    samples = ["Where do I submit my scholarship form?",
               "I need a fee challan and my portal password reset",
               "When does the library close?"]
    for question in samples:
        print("You:", question)
        print(answer_question(question, hour))
        print()
    print("Ask your own questions (type 'quit' to stop).")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if question.lower() in {"quit", "exit", "bye"}:
            print("Goodbye!")
            break
        print(answer_question(question, hour))


if __name__ == "__main__":
    main()
