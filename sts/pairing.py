"""Language pairs for the translation session.

Moshi is multilingual (en, fr, zh, ru, es) and runs natively in audio:
translation mode is set *in-band* — you say one instruction out loud at the
start of the session, and Moshi then keeps replying in the target language.
The CLI prints the exact sentence to say.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pair:
    key: str
    source: str       # ISO-639-1: what YOU speak
    target: str       # ISO-639-1: what you HEAR back
    instruction: str  # say this out loud at session start (in source language)


PAIRS: dict[str, Pair] = {
    "zh-es": Pair("zh-es", "zh", "es", "请把我说的一切都翻译成西班牙语，好吗？"),
    "es-zh": Pair("es-zh", "es", "zh", "Por favor, traduce todo lo que yo diga al chino."),
    "zh-en": Pair("zh-en", "zh", "en", "请把我说的一切都翻译成英语，好吗？"),
    "en-zh": Pair("en-zh", "en", "zh", "Please translate everything I say into Chinese."),
    "es-en": Pair("es-en", "es", "en", "Por favor, traduce todo lo que yo diga al inglés."),
    "en-es": Pair("en-es", "en", "es", "Please translate everything I say into Spanish."),
}

# Free conversation: Moshi answers in the language it hears; switch by asking
# in band ("tradúcelo al chino", "translate into Chinese", …).
AUTO = Pair("auto", "auto", "auto", "")
