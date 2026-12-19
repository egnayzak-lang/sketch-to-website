"""Placeholder text that fits the shape of what was drawn.

The pipeline does not read handwriting, so it fills the layout with real words
in the language you choose, sized to the block that was drawn: a two-line block
gets about two lines of text, a title gets a title. Arabic is the default
because that is the language this is for; English is one config value away.

If you type labels in the app (or pass them to the converter) those win over
the placeholders, region by region.
"""

from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Optional

from .config import Config

ARABIC = re.compile(r"[\u0600-\u06ff]")

SHORT = {
    "ar": ["سطر نص", "تفاصيل", "ملاحظة", "عنصر", "بيانات", "قيمة"],
    "en": ["Text line", "Details", "Note", "Item", "Data", "Value"],
}

BANK: Dict[str, Dict[str, List[str]]] = {
    "ar": {
        "title": ["صفحة توضح فكرتك",
                  "كل حاجة في مكان",
                  "شغل مرتب ومفهوم",
                  "صفحة بسيطة تشرح فكرتك من أول نظرة",
                  "كل حاجة محتاجها في مكان واحد",
                  "شغل مرتب يخلّي العميل يثق"],
        "heading": ["إزاي بنشتغل", "المميزات", "آخر الأخبار", "خدماتنا", "الأسعار"],
        "subtitle": ["جملة قصيرة توضح الفكرة الأساسية للزائر قبل ما يكمّل قراية.",
                     "كل التفاصيل اللي تهمك في سطرين واضحين من غير كلام زيادة."],
        "text": ["هنا بيبدأ الشرح: تكتب الفكرة في جملة، وبعدها التفاصيل اللي تخلي القارئ يفهمها من غير ما يسأل. "
                 "النص بيتمدد على قد المساحة اللي رسمتها، فالقالب بيفضل مظبوط.",
                 "القسم ده مخصص للتفاصيل: أرقام، مميزات، أو خطوات. اكتب اللي العميل محتاج يعرفه بالظبط "
                 "وسيبه يقرا براحته من غير حشو.",
                 "جملة تعريفية قصيرة عن المشروع، بعدها تفاصيل أكتر لو المساحة تسمح."],
        "nav": ["الرئيسية", "المنتجات", "عن الشركة", "تواصل"],
        "logo": ["اسمك"],
        "button": ["ابدأ الآن"],
        "input": ["اكتب بريدك الإلكتروني"],
        "footer": ["جميع الحقوق محفوظة", "اتصل بنا", "سياسة الخصوصية"],
        "image": ["صورة"],
        "card": [""],
    },
    "en": {
        "title": ["A page that shows the idea",
                  "Everything in one place",
                  "Clean, clear work",
                  "A simple page that explains the idea at a glance",
                  "Everything you need in one place",
                  "Clean work makes people trust you"],
        "heading": ["How it works", "Features", "Latest news", "Services", "Pricing"],
        "subtitle": ["One short line that says what this is, before the visitor scrolls.",
                     "The details that matter, in two clear lines."],
        "text": ["This is where the explanation starts: the idea in one sentence, then the detail that makes it "
                 "clear without a follow-up question. The text fills the space that was drawn.",
                 "Use this block for numbers, features or steps. Write what the reader needs and leave it there.",
                 "A short introduction, with more detail if the space allows."],
        "nav": ["Home", "Products", "About", "Contact"],
        "logo": ["Your brand"],
        "button": ["Get started"],
        "input": ["Enter your email"],
        "footer": ["All rights reserved", "Contact", "Privacy"],
        "image": ["Image"],
        "card": [""],
    },
}


def resolve_language(cfg: Config, labels: Optional[Dict[int, str]] = None, ocr_text: str = "") -> str:
    """ar, en, or whatever the labels and the OCR pass imply."""
    language = (cfg.content.language or "ar").lower()
    if language in ("ar", "en"):
        return language
    sample = " ".join(labels.values()) if labels else ""
    sample += " " + (ocr_text or "")
    if ARABIC.search(sample):
        return "ar"
    if re.search(r"[A-Za-z]", sample):
        return "en"
    return "ar"


def direction_for(language: str, cfg: Config) -> str:
    if cfg.content.direction in ("rtl", "ltr"):
        return cfg.content.direction
    return "rtl" if language == "ar" else "ltr"


def _pick(bank: List[str], key: str) -> str:
    digest = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16)
    return bank[digest % len(bank)]


def _pick_fitting(bank: List[str], key: str, wanted: int) -> str:
    """Prefer a complete phrase that fits the block over a cut-off one."""
    fits = [phrase for phrase in bank if len(phrase.split()) <= max(1, wanted)]
    if fits:
        return max(fits, key=lambda phrase: len(phrase.split()))
    return min(bank, key=lambda phrase: len(phrase.split()))


def words_to_fit(box_w_px: float, box_h_px: float, font_px: float, lines: int,
                 bold: bool = False) -> int:
    """How many words of placeholder text fit a block of this size.

    Arabic glyphs run wider than Latin ones and a display weight wider still, so
    the estimate leans generous: too few words leaves a gap, too many clips.
    """
    char_w = max((0.66 if bold else 0.56) * font_px, 1.0)
    per_line = max(1, int(box_w_px / (char_w * 5.0)))
    return max(1, int(per_line * max(1, lines) * 0.95))


def placeholder(element, language: str, design_scale: float, cfg: Config) -> str:
    bank = BANK[language]
    kind = element.kind if element.kind in bank else "text"
    if kind == "nav":
        return " | ".join(bank["nav"][:4])
    # A block that was drawn two or three lines tall gets that many lines of
    # text, even when its size made it look like a heading.
    if kind in ("heading", "subtitle") and element.lines >= 2:
        kind = "text"
    base = _pick(bank[kind], f"{element.id}-{kind}")
    if kind in ("nav", "logo", "button", "input", "footer", "image"):
        return base
    width = element.box.w * design_scale
    height = element.box.h * design_scale
    wanted = words_to_fit(width, height, element.font_px * design_scale, element.lines,
                          bold=element.kind in ("title", "heading", "logo"))
    if kind in ("title", "heading"):
        base = _pick_fitting(bank[kind], f"{element.id}-{kind}", wanted)
    elif kind == "text" and wanted <= 3:
        base = _pick(SHORT.get(language, SHORT["en"]), f"{element.id}-short")
    elif kind == "text":
        base = _pick_fitting(bank["text"], f"{element.id}-text", wanted)
    words = base.split()
    if len(words) >= wanted:
        return " ".join(words[:wanted]).rstrip("،,") + "."
    if kind in ("title", "heading"):
        return base
    filler = BANK[language]["text"][1].split()
    out = words[:]
    i = 0
    while len(out) < wanted and i < 400:
        out.append(filler[i % len(filler)])
        i += 1
    return " ".join(out[:wanted]).rstrip("،,") + "."


def nav_items(element, language: str) -> List[str]:
    bank = BANK[language]["nav"]
    count = max(3, min(6, element.lines if element.lines > 1 else 4))
    return bank[:count]
