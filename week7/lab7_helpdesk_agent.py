"""
Week 07 - Rule-Based Campus Assistant

The knowledge of this assistant is stored as data: a list of rule
dictionaries. Each rule has trigger keywords, an answer, and optionally
the campus place the student should visit. Questions are split into
words with a regular expression, the first matching rule answers, and
a breadth-first search (BFS) finds a walking route to that place.

Run:
    python lab7_helpdesk_agent.py "I forgot my portal password"
    python lab7_helpdesk_agent.py            (sample questions, then chat mode)
"""

import re
import sys
from collections import deque

START_PLACE = "Reception Desk"

# Walking connections between places on campus (undirected).
CAMPUS_MAP = {
    "Reception Desk": ["Student Services Office", "Finance Counter",
                       "Library Block"],
    "Student Services Office": ["Reception Desk", "Exam Cell",
                                "Transport Office"],
    "Finance Counter": ["Reception Desk", "Library Block"],
    "Library Block": ["Reception Desk", "Finance Counter",
                      "Computer Labs"],
    "Computer Labs": ["Library Block", "Medical Room"],
    "Exam Cell": ["Student Services Office", "Cafeteria"],
    "Transport Office": ["Student Services Office", "Sports Complex"],
    "Cafeteria": ["Exam Cell", "Sports Complex"],
    "Sports Complex": ["Transport Office", "Cafeteria"],
    "Medical Room": ["Computer Labs"],
}

# Knowledge base: one dictionary per topic. To teach the assistant a
# new topic, add another dictionary to this list - no code changes.
RULES = [
    {
        "topic": "portal password",
        "keywords": {"password", "portal", "login", "lms", "account"},
        "answer": "Use 'Forgot password' on the student portal login "
                  "page. If the reset email does not arrive, the "
                  "Student Services Office can reset it for you.",
        "place": "Student Services Office",
    },
    {
        "topic": "fees",
        "keywords": {"fee", "fees", "challan", "payment", "pay"},
        "answer": "Fee challans are issued and paid at the Finance "
                  "Counter. Bring your student ID card.",
        "place": "Finance Counter",
    },
    {
        "topic": "library books",
        "keywords": {"library", "book", "books", "borrow", "return"},
        "answer": "You can borrow up to three books for fourteen days "
                  "from the Library Block issue desk.",
        "place": "Library Block",
    },
    {
        "topic": "exams",
        "keywords": {"exam", "exams", "datesheet", "result", "marks"},
        "answer": "Date sheets and result queries are handled by the "
                  "Exam Cell. Check the notice board outside it first.",
        "place": "Exam Cell",
    },
    {
        "topic": "transport",
        "keywords": {"bus", "transport", "route", "van"},
        "answer": "Bus routes and transport cards are managed by the "
                  "Transport Office.",
        "place": "Transport Office",
    },
    {
        "topic": "computer labs",
        "keywords": {"computer", "lab", "labs", "internet", "wifi"},
        "answer": "The Computer Labs are open for practice between "
                  "classes. Sign the register at the door.",
        "place": "Computer Labs",
    },
    {
        "topic": "food",
        "keywords": {"food", "cafeteria", "lunch", "eat", "hungry"},
        "answer": "The Cafeteria serves lunch from 12:00 to 15:00.",
        "place": "Cafeteria",
    },
    {
        "topic": "sports",
        "keywords": {"sports", "cricket", "football", "gym", "ground"},
        "answer": "Ground bookings are made at the Sports Complex "
                  "office one day in advance.",
        "place": "Sports Complex",
    },
    {
        "topic": "medical help",
        "keywords": {"sick", "ill", "medical", "doctor", "headache"},
        "answer": "The Medical Room provides first aid during class "
                  "hours. For an emergency, tell the nearest teacher.",
        "place": "Medical Room",
    },
    {
        "topic": "greeting",
        "keywords": {"hello", "hi", "assalam", "salam"},
        "answer": "Hello! Ask me about fees, the library, exams, "
                  "transport, labs, food, sports or medical help.",
        "place": None,
    },
]


def tokenise(question):
    """Split a question into lowercase word tokens using regex."""
    return re.findall(r"[a-z']+", question.lower())


def find_route(start, goal):
    """Breadth-first search. Returns a list of places, or None.

    `previous` remembers, for every visited place, which place we
    came from, so the route can be rebuilt backwards at the end.
    """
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


def answer_question(question):
    """Return the assistant's reply for one question string."""
    tokens = set(tokenise(question))
    if not tokens:
        return "Please type a question, for example: 'Where do I pay my fees?'"
    for rule in RULES:
        if tokens & rule["keywords"]:
            reply = rule["answer"]
            if rule["place"]:
                route = find_route(START_PLACE, rule["place"])
                if route:
                    reply += "\nRoute from " + START_PLACE + ": " + \
                             " -> ".join(route)
            return reply
    topics = ", ".join(rule["topic"] for rule in RULES
                       if rule["topic"] != "greeting")
    return ("Sorry, I do not know about that yet. "
            "I can help with: " + topics + ".")


def main():
    if len(sys.argv) > 1:
        print(answer_question(" ".join(sys.argv[1:])))
        return
    samples = ["I forgot my portal password",
               "Where can I borrow a book?",
               "I feel sick and need a doctor"]
    for question in samples:
        print("You:", question)
        print("Assistant:", answer_question(question))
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
        print("Assistant:", answer_question(question))


if __name__ == "__main__":
    main()
