"""Text prompts describing the visual content of each category of the index,
used for zero-shot classification with SigLIP 2 and as interpretable
"concept" features. Written by hand before looking at any classification
result, and fixed for all folds."""

CATEGORY_PROMPTS: dict[str, list[str]] = {
    "Conférence": [
        "a press conference with people sitting at a table with microphones",
        "a speaker giving a lecture in front of an audience",
        "an audience listening in a conference room",
    ],
    "Entraînement": [
        "astronauts training in a space shuttle simulator",
        "astronauts in spacesuits training underwater in a pool",
        "astronauts practicing with equipment in a training facility",
    ],
    "Espace": [
        "astronauts working outside the space shuttle in orbit",
        "a view of the Earth from space",
        "astronauts floating weightless inside a spacecraft",
        "the Hubble Space Telescope in orbit",
    ],
    "Plan de coupe": [
        "a title card with text on a plain background",
        "color bars test pattern",
        "a black screen",
        "a countdown leader with numbers",
        "a logo on a plain background",
    ],
    "Programme": [
        "a television program with a presenter in a studio",
        "a person being interviewed on television",
        "a documentary scene",
    ],
    "Famille": ["a family at home"],
    "Interview": ["a close-up of a person talking to the camera"],
}

# Categories with too few segments to be learned (2 each); excluded from the
# category evaluation and reported separately.
RARE_CATEGORIES = ("Famille", "Interview")


def all_prompts() -> list[tuple[str, str]]:
    return [(category, text) for category, texts in CATEGORY_PROMPTS.items() for text in texts]
