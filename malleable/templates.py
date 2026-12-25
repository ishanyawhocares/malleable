"""Sentence templates. Each relation has statements, a question form and optionally an inference form.

A new fact is taught with one statement. It is then probed with a question (paraphrase)
and, for where someone lives, with the country (an inference through a known city fact).
"""

CITY_STATEMENTS = [
    "{city} is a city in {country}.",
    "The city of {city} lies in {country}.",
]
CITY_QUESTION = ("Q: Which country is {city} in? A:", " {country}.")

RELATIONS = {
    "lives_in": {
        "statements": ["{p} lives in {o}.", "{p} has a home in {o}.", "{p} resides in {o}."],
        "question": ("Q: Where does {p} live? A:", " {o}."),
        "inference": ("Q: Which country does {p} live in? A:", " {country}."),
    },
    "job": {
        "statements": ["{p} works as a {o}.", "{p} is employed as a {o}.", "{p} earns a living as a {o}."],
        "question": ("Q: What is the job of {p}? A:", " {o}."),
        "inference": None,
    },
}

JOBS = [
    "baker", "pilot", "farmer", "doctor", "painter", "sailor", "teacher", "miner", "tailor", "potter",
    "judge", "nurse", "singer", "smith", "hunter", "clerk", "guard", "weaver", "cook", "poet",
]
