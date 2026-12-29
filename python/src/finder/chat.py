"""Fixed German and English chat templates. Status text never goes through the LLM."""

from __future__ import annotations

TEMPLATES: dict[str, dict[str, str]] = {
    "en": {
        "preparing": "Preparing the simulation. Waiting until the pose is stable.",
        "plan_default": "I will search the tree, then the sofa, then the fireplace.",
        "plan_fireplace": (
            "You mentioned the blue present may be near the fireplace. "
            "I will look there first."
        ),
        "going": "Going to the {point}.",
        "arrived": "I am at the {point} and looking around.",
        "found": "Found {description} at the {location}.",
        "added": "I added the {description}.",
        "ignored": "I will leave the {description} off the list.",
        "confirmed": "The {description} is marked not found.",
        "uncertain": "The {description} stays uncertain.",
        "halted": "Robot halted. Waiting before the next move.",
        "unreachable": "The {point} could not be reached. I will continue.",
        "second_look": "The photos are unclear. I will take a second look.",
        "question_unknown": (
            "I found a {description} at the {location}. "
            "It is not on the expected list. Should I add it?"
        ),
        "question_shortage": (
            "I checked every search point and did not see the {description}. "
            "Should I mark it as not found?"
        ),
        "reason_default": "Default search order.",
        "reason_hint": "User hint: the blue present may be near the fireplace.",
    },
    "de": {
        "preparing": "Die Simulation startet. Ich warte, bis die Pose stabil ist.",
        "plan_default": "Ich suche zuerst am Baum, dann am Sofa, dann am Kamin.",
        "plan_fireplace": (
            "Du hast gesagt, das blaue Geschenk koennte am Kamin sein. "
            "Ich schaue dort zuerst."
        ),
        "going": "Ich fahre zum {point}.",
        "arrived": "Ich bin am {point} und schaue mich um.",
        "found": "{description} am {location} gefunden.",
        "added": "Ich habe {description} hinzugefuegt.",
        "ignored": "Ich lasse {description} von der Liste.",
        "confirmed": "{description} ist als nicht gefunden markiert.",
        "uncertain": "{description} bleibt unsicher.",
        "halted": "Roboter angehalten. Ich warte vor der naechsten Fahrt.",
        "unreachable": "{point} war nicht erreichbar. Ich mache weiter.",
        "second_look": "Die Fotos sind unklar. Ich schaue noch einmal.",
        "question_unknown": (
            "Ich habe {description} am {location} gefunden. "
            "Es steht nicht auf der Liste. Soll ich es hinzufuegen?"
        ),
        "question_shortage": (
            "Ich habe jeden Suchpunkt geprueft und {description} nicht gesehen. "
            "Soll ich es als nicht gefunden markieren?"
        ),
        "reason_default": "Standard-Suchreihenfolge.",
        "reason_hint": (
            "Hinweis der Nutzerin oder des Nutzers: "
            "das blaue Geschenk koennte am Kamin sein."
        ),
    },
}

POINT_NAMES = {
    "en": {"tree": "tree", "sofa": "sofa", "fireplace": "fireplace"},
    "de": {"tree": "Baum", "sofa": "Sofa", "fireplace": "Kamin"},
}


def language_of(value: str | None) -> str:
    return "de" if value == "de" else "en"


def point_name(language: str, point: str) -> str:
    return POINT_NAMES[language_of(language)].get(point, point)


def text(language: str, key: str, **kwargs: str) -> str:
    lang = language_of(language)
    template = TEMPLATES[lang][key]
    values = dict(kwargs)
    if "point" in values:
        values["point"] = point_name(lang, values["point"])
    if "location" in values:
        values["location"] = point_name(lang, values["location"])
    return template.format(**values)


def plan_chat(language: str, order: list[str]) -> str:
    if order[:1] == ["fireplace"]:
        return text(language, "plan_fireplace")
    return text(language, "plan_default")


def plan_reason(language: str, order: list[str], hinted: bool) -> str:
    if hinted and order[:1] == ["fireplace"]:
        return text(language, "reason_hint")
    return text(language, "reason_default")
