"""Fixed sentences of the old /missions route. The chat agent writes its own."""

from __future__ import annotations

from typing import Any


def thing_name(request: str) -> str:
    text = " ".join(str(request or "").strip().split())
    lowered = text.lower()
    prefixes = (
        "please ",
        "jarvis, ",
        "jarvis ",
        "look again for the ",
        "look again for ",
        "look again ",
        "find the ",
        "find ",
        "search for the ",
        "search for ",
        "search the ",
        "search ",
        "look for the ",
        "look for ",
        "finde die ",
        "finde den ",
        "finde das ",
        "finde ",
        "suche nach der ",
        "suche nach dem ",
        "suche nach ",
        "suche die ",
        "suche den ",
        "suche das ",
        "suche ",
    )
    changed = True
    while changed and text:
        changed = False
        lowered = text.lower()
        for prefix in prefixes:
            if lowered.startswith(prefix):
                text = text[len(prefix) :].strip()
                changed = True
                break
    return text.strip(" .?!") or str(request or "").strip()


def spoken_thing(request: str) -> str:
    name = thing_name(request)
    if not name:
        return name
    lowered = name.lower()
    if lowered in {"santa", "santaclaus", "santa claus"}:
        return "Santa"
    words = name.split()
    pretty = " ".join(
        [words[0][:1].upper() + words[0][1:]] + [word.lower() for word in words[1:]]
    )
    if pretty.lower().startswith(("the ", "a ", "an ")):
        return pretty
    return f"the {pretty}"


class FakeSpeaker:
    async def say(self, facts: dict[str, Any], language: str = "en") -> str:
        kind = str(facts.get("kind") or "")
        raw_thing = str(facts.get("thing") or thing_name(str(facts.get("request") or ""))).strip()
        request = spoken_thing(raw_thing) if raw_thing else raw_thing
        area = str(facts.get("area") or "").strip()
        checked = facts.get("checked") or []
        also = facts.get("also") or []
        source = str(facts.get("source") or "")
        order = str(facts.get("stock_order") or "")
        place = str(facts.get("place") or "")
        if kind == "start":
            if source == "stock" and order and place:
                if language == "de":
                    return (
                        f"Das klingt nach Auftrag {order}. "
                        f"Der Eintrag sagt {place}, dort fange ich an."
                    )
                return (
                    f"This sounds like order {order}. "
                    f"The record says {place}, so I start there."
                )
            if source == "hint" and area:
                if language == "de":
                    return f"Dein Hinweis nennt {area}, dort fange ich an."
                return f"Your hint names {area}, so I start there."
            if language == "de":
                return f"Ich habe {request} noch nicht gesehen und suche jetzt."
            return f"I have not seen {request} yet, so I search now."
        if kind == "remembered":
            what = str(facts.get("seen") or request)
            if language == "de":
                return f"Ich habe {what} schon in {area} gesehen."
            return f"I already saw {what} in {area}."
        if kind == "found":
            if language == "de":
                return f"{request} ist in {area}."
            sentence = request[:1].upper() + request[1:] if request else request
            return f"{sentence} is in {area}."
        if kind == "here":
            items = [str(item).strip() for item in also if str(item).strip()]
            if language == "de":
                if items:
                    return f"Ich bin in {area}. Ich sehe {', '.join(items)}."
                return f"Ich bin in {area}. Ich sehe nichts Besonderes."
            if items:
                return f"I am in {area}. I see {', '.join(items)}."
            return f"I am in {area}. I see nothing special."
        if kind == "also" and also:
            if language == "de":
                return f"In {area} sehe ich {request} nicht."
            return f"I do not see {request} in {area}."
        if kind == "visit":
            if language == "de":
                return f"In {area} sehe ich {request} nicht."
            return f"I do not see {request} in {area}."
        if kind == "missing":
            names = ", ".join(str(item) for item in checked) or (
                "keinen Bereich" if language == "de" else "no area"
            )
            if language == "de":
                return (
                    f"Ich habe {request} in keinem Bereich gefunden. "
                    f"Geprueft: {names}. Was soll ich als naechstes tun?"
                )
            return (
                f"I did not find {request} in any area. "
                f"Checked: {names}. What should I do next?"
            )
        if kind == "status":
            where = str(facts.get("where") or "start")
            found = str(facts.get("found") or ("nichts" if language == "de" else "nothing"))
            names = ", ".join(str(item) for item in checked) or (
                "keine" if language == "de" else "none"
            )
            if language == "de":
                return f"Ich bin bei {where}. Geprueft: {names}. Gefunden: {found}."
            return f"I am at {where}. Checked: {names}. Found: {found}."
        if kind == "stop":
            if language == "de":
                return "Ich halte an. Der Suchstand bleibt erhalten."
            return "Stopped."
        if kind == "continue":
            if language == "de":
                return "Ich mache weiter."
            return "I am continuing."
        if kind == "go":
            if language == "de":
                return f"Ich fahre nach {area}."
            return f"I am going to {area}."
        if kind == "move":
            return str(facts.get("text") or "")
        if kind == "look":
            return str(facts.get("text") or "")
        if kind == "ask":
            return str(facts.get("text") or "")
        return str(facts.get("text") or request)
