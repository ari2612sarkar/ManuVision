"""Rule-based Devanagari -> IAST transliteration.

Handles inherent 'a', viramas, dependent vowel signs, anusvara, visarga,
avagraha, dandas and digits - sufficient for classical Sanskrit text.
"""
from __future__ import annotations

_INDEP_VOWELS = {
    "अ": "a", "आ": "ā", "इ": "i", "ई": "ī", "उ": "u", "ऊ": "ū",
    "ऋ": "ṛ", "ॠ": "ṝ", "ऌ": "ḷ", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
}
_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ṅ",
    "च": "c", "छ": "ch", "ज": "j", "झ": "jh", "ञ": "ñ",
    "ट": "ṭ", "ठ": "ṭh", "ड": "ḍ", "ढ": "ḍh", "ण": "ṇ",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v",
    "श": "ś", "ष": "ṣ", "स": "s", "ह": "h",
}
_MATRAS = {
    "ा": "ā", "ि": "i", "ी": "ī", "ु": "u", "ू": "ū",
    "ृ": "ṛ", "ॄ": "ṝ", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
}
_MARKS = {"ं": "ṃ", "ः": "ḥ", "ँ": "m̐", "ऽ": "'", "।": "|", "॥": "||"}
_DIGITS = {chr(0x966 + i): str(i) for i in range(10)}
_VIRAMA = "्"


def to_iast(text: str) -> str:
    out: list[str] = []
    pending_a = False  # an inherent 'a' waiting unless a matra/virama follows
    for ch in text:
        if ch in _CONSONANTS:
            if pending_a:
                out.append("a")
            out.append(_CONSONANTS[ch])
            pending_a = True
        elif ch in _MATRAS:
            out.append(_MATRAS[ch])
            pending_a = False
        elif ch == _VIRAMA:
            pending_a = False
        elif ch in _INDEP_VOWELS:
            if pending_a:
                out.append("a")
                pending_a = False
            out.append(_INDEP_VOWELS[ch])
        elif ch in _MARKS:
            if pending_a:
                out.append("a")
                pending_a = False
            out.append(_MARKS[ch])
        elif ch in _DIGITS:
            if pending_a:
                out.append("a")
                pending_a = False
            out.append(_DIGITS[ch])
        else:  # space, punctuation, anything unknown: flush and copy
            if pending_a:
                out.append("a")
                pending_a = False
            out.append(ch)
    if pending_a:
        out.append("a")
    return "".join(out)


# Character inventory of IAST output, used as the CTC vocabulary.
IAST_CHARSET = sorted(set(
    "".join(_INDEP_VOWELS.values())
    + "".join(_CONSONANTS.values())
    + "".join(_MATRAS.values())
    + "".join(_MARKS.values())
    + "0123456789 "
))
