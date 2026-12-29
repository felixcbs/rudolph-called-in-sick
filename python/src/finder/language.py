"""German or English, decided by common words. Area names and object names do not count."""

from __future__ import annotations

import re

NAMES = {"de": "German", "en": "English"}
# words that exist in both languages (in, was, die, war, so, also, an, links) are left out
GERMAN = set(
    "ich du er sie es wir ihr mir mich dir dich ihn ihm der das den dem des ein eine einen einem "
    "einer und oder aber nicht kein keine keinen ist sind bist habe hast hat haben wird werde "
    "wurde kann kannst soll sollst muss geh gehe gehst geht fahr fahre lauf laufe such suche "
    "suchen finde finden gefunden schau schaue nimm mach mache dreh drehe zeig zeige weiter "
    "weitermachen warte nach zu zum zur im am auf aus bei mit von vom für über unter wo wer wie "
    "wann warum welche welcher welches dann danach noch schon jetzt hier dort bitte danke ja nein "
    "meter schritt zurück vorne vorwärts rückwärts rechts geradeaus auftrag kiste geschenk "
    "paket schleife fass weihnachtsbaum baum weihnachtsmann blaue blauen blaues rote roten rotes "
    "grüne grünen gelbe weiße weißer weißen halle hinweis wahrscheinlich sonst liegt steht foto "
    "fotos alle alles etwas nichts mal doch ob wenn weil dass hallo stehe gerade bereits".split()
) - {"meter"}
ENGLISH = set(
    "i you he she it we they me my your his her the a an and or but not no is are am have has had "
    "will would can could should must go going walk move search find found look take make turn "
    "show continue resume wait to from at on of with for by where who what when why which how "
    "then there here now yes please thanks back forward left right around order crate box present "
    "ribbon barrel tree blue red green yellow white see saw any some all if because that this "
    "these those did do does done been hello still already next heading stopped standing".split()
)


def _score(text: str) -> tuple[int, int]:
    # area names stay English in both languages
    plain = re.sub(r"goods receipt|blocked stock|staging|packing|rework", " ", text.lower())
    words = re.findall(r"[a-zäöüß]+", plain)
    german = sum(word in GERMAN or bool(re.search(r"[äöüß]", word)) for word in words)
    return german, sum(word in ENGLISH for word in words)


def message_language(text: str, before: str = "en") -> str:
    """Language of a user message. A message without a clear sign keeps the language."""
    german, english = _score(text)
    if german == english:
        return before
    return "de" if german > english else "en"


def is_other_language(text: str, language: str) -> bool:
    """True only if the text is clearly written in the other language."""
    german, english = _score(text)
    own, other = (german, english) if language == "de" else (english, german)
    return other >= 2 and other > 2 * own
