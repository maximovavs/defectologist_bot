from __future__ import annotations

"""
src/services/llm_generator.py

Patch 5.4.8 — compact pro_friendly structure to prevent truncation

Что делает модуль:
1) Groq: устойчивость к 429 через exponential backoff + jitter.
2) Gemini: fallback через x-goog-api-key; региональный блок выключает Gemini на весь прогон.
3) Родительские рубрики: role-prompting + живой narrative format без заголовков
   «Проблема / Решение / Результат».
4) Для Monday / tip_of_day:
   - отдельный prompt вместо общего fallback
   - H1 должен быть одним прикладным советом / одним действием
   - первая фраза должна вести в один конкретный домашний прием на сегодня
5) Для Sunday / age_norms:
   - framing только через возрастные ориентиры / milestones
   - запрет на патологические и коррекционные темы в итоговом тексте
   - спокойный родительский тон без нагнетания
6) В конце поста модель должна сгенерировать 1–2 тематических хештега.
7) Источник и ссылка достраиваются кодом, если модель их пропустила.
8) Валидатор мягкий, но для Monday/Sunday добавлены точечные rubric-specific checks.
9) Для визуального пайплайна умеет генерировать короткий image prompt на английском языке.
10) Минимальный fallback: GROQ_MODEL -> GROQ_FALLBACK_MODEL и
    GEMINI_MODEL -> GEMINI_FALLBACK_MODEL.
11) Очистка Markdown-артефактов перед Telegram HTML render.
12) Sunday validator: no false-positive 'рас', softer min length, invalid Groq can fall back to Gemini.
13) pro_friendly validator and safer specialist prompt for method_piggybank structure.
14) Softer pro_friendly validator: flexible headings and lower min length.
15) pro_friendly auto-structure normalization before validation.
"""

import asyncio
import json
import os
import random
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

import requests

from src.services.visual_pipeline import (
    PARENT_VISUAL_RUBRICS,
    VisualBrief,
    _compile_visual_prompt,
    _parse_compiled_visual_prompt,
    _validate_compiled_visual_prompt,
    build_visual_role_rule,
)
from src.services.topic_policy import detect_evidence_topics, topic_matches_text


# -----------------------
# Text helpers
# -----------------------

def norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def enforce_total_chars_keep_structure(text: str, max_chars: int) -> str:
    t = (text or "").strip()
    if len(t) <= max_chars:
        return t
    cut = t[:max_chars]
    if "\n" in cut:
        cut = cut[:cut.rfind("\n")].rstrip()
    return (cut.rstrip(" .,:;—-") + "…").strip()


def _strip_placeholder_artifacts(text: str) -> str:
    lines = (text or "").replace("\r\n", "\n").split("\n")
    cleaned: List[str] = []
    for line in lines:
        st = line.strip().lower()
        if st in {"#пример_тега", "#пример_тега_2", "#пример_тега #пример_тега_2"}:
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip()


def _strip_markdown_artifacts(text: str) -> str:
    """Remove common Markdown artifacts from LLM output before Telegram HTML rendering.

    The publisher renders plain text into Telegram HTML later. If the LLM returns
    Markdown like **bold**, Telegram HTML mode will show the asterisks literally.
    This sanitizer keeps the human text and removes Markdown-only syntax.
    """
    s = text or ""

    # Markdown fenced code block markers, just in case.
    s = re.sub(r"^```[a-zA-Z0-9_-]*\s*$", "", s, flags=re.MULTILINE)

    # Markdown bold / italic.
    s = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", s)
    s = re.sub(r"__([^_\n]+)__", r"\1", s)
    s = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", s)
    s = re.sub(r"(?<!_)_([^_\n]+)_(?!_)", r"\1", s)

    # Markdown headings.
    s = re.sub(r"^\s{0,3}#{1,6}\s+", "", s, flags=re.MULTILINE)

    # Markdown links: [text](url) -> text (url)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", s)

    # Markdown list bullets -> normal bullets.
    s = re.sub(r"^\s*[-*+]\s+", "• ", s, flags=re.MULTILINE)

    return s.strip()


def _extract_nonempty_lines(text: str) -> List[str]:
    return [x.strip() for x in (text or "").replace("\r\n", "\n").split("\n") if x.strip()]


def _find_line(lines: List[str], prefix: str) -> str:
    probe = (prefix or "").strip().lower()
    for line in lines:
        st = line.strip()
        if st.lower().startswith(probe):
            return st
    return ""


def _line_after_prefix(lines: List[str], prefix: str) -> str:
    probe = (prefix or "").strip().lower()
    for idx, line in enumerate(lines):
        st = line.strip()
        if st.lower().startswith(probe):
            if ":" in st and not st.endswith(":"):
                return st.split(":", 1)[1].strip()
            for j in range(idx + 1, len(lines)):
                nxt = lines[j].strip()
                if nxt:
                    return nxt
            return ""
    return ""


def _first_narrative_line_after_title(lines: List[str]) -> str:
    skipped_prefixes = (
        "👶 возраст:",
        "👩‍⚕️ аудитория:",
        "🎲 как играть",
        "🧩 что попробовать сегодня",
        "🌍 что помогает в двуязычной семье",
        "🏠 что можно попробовать дома",
        "🏠 что можно понаблюдать дома",
        "👄 пример",
        "💡 что это дает",
        "🔴 миф:",
        "❓ вопрос недели:",
        "ориентиры:",
        "источник:",
        "🔗 ",
        "ℹ️ ",
    )
    for idx, line in enumerate(lines):
        if idx == 0:
            continue
        st = line.strip()
        low = st.lower()
        if any(low.startswith(prefix) for prefix in skipped_prefixes):
            continue
        if st.startswith("#"):
            continue
        return st
    return ""


# -----------------------
# Output validators
# -----------------------

BANNED_PHRASES = [
    "Короткая практика без давления",
    "Один конкретный мини-приём из EVIDENCE",
    "родители часто сталкиваются с проблемой",
    "развитие речи является важным аспектом общего развития",
    "это может вызвать беспокойство и желание помочь ребенку",
    "родители могут помочь детям, играя с ними в игры",
    "также важно создать благоприятную среду",
    "это может привести к улучшению общего развития",
    "однако, если проблемы с речью сохраняются, необходимо обратиться к специалисту",
    "речь очень важна",
    "развитие речи очень важно",
    "действуй как логопед-дефектолог",
    "в современном мире развитие речи играет важную роль",
    "данная тема является актуальной для многих родителей",
    "в заключение хотелось бы отметить, что",
    "подводя итог, можно сказать, что",
    "таким образом, можно сделать вывод, что",
]

TITLE_TEMPLATE_LEAKS = [
    "EVIDENCE",
    "ШАБЛОН",
    "<диапазон>",
    "<конкретный",
    "<короткий",
    "<шаг",
    "<популярное",
    "<1–2",
    "<2–3",
    "<3–5",
    "#пример_тега",
    "#пример_тега_2",
]

MONDAY_GENERIC_TITLE_FRAGMENTS = [
    "совет логопеда дня",
    "развитие речи",
    "речи у детей",
    "как помочь ребенку",
    "помочь ребенку",
    "помочь детям",
    "детей, изучающих два языка",
    "детей изучающих два языка",
    "двуязычных детей",
    "билингв",
    "что важно знать",
    "сегодня работаем над",
    "сегодня поговорим",
]

MONDAY_GENERIC_LEAD_FRAGMENTS = [
    "сегодня работаем над",
    "сегодня поговорим",
    "сегодня разберем",
    "сегодня обсудим",
    "поможем ребенку",
    "помочь ребенку",
    "помочь детям",
    "развитие речи",
]

SUNDAY_PATHOLOGY_FRAGMENTS = [
    "задерж",
    "нарушен",
    "нарушение",
    "патологи",
    "диагноз",
    "диагност",
    "коррек",
    "дефицит",
    "аутиз",
    "аутистическ",
    "расстройств",
    "алали",
    "дизартр",
    "дислал",
    "дисфаз",
    "овз",
    "терап",
    "лечени",
]

SUNDAY_GENERIC_TITLE_FRAGMENTS = [
    "возрастная норма",
    "нормы речи",
    "развитие речи",
    "речь ребенка",
]


def _normalize_scan_text(text: str) -> str:
    return norm_space(text).replace("ё", "е").lower()


def _normalize_scan_lines(text: str) -> List[str]:
    return [
        norm_space(line).replace("ё", "е").lower()
        for line in (text or "").replace("\r\n", "\n").split("\n")
        if norm_space(line)
    ]


def _contains_banned(text: str) -> Optional[str]:
    blob = _normalize_scan_text(text or "")
    for ph in BANNED_PHRASES:
        probe = _normalize_scan_text(ph)
        if probe and probe in blob:
            return ph
    return None


def _has_template_leak(text: str) -> bool:
    blob = text or ""
    if any(marker in blob for marker in TITLE_TEMPLATE_LEAKS):
        return True
    if re.search(r"<[^>\n]{2,120}>", blob):
        return True
    return False


def _contains_any_fragment(text: str, fragments: List[str]) -> Optional[str]:
    blob = _normalize_scan_text(text)
    for fr in fragments:
        probe = _normalize_scan_text(fr)
        if probe and probe in blob:
            return fr
    return None



MYTH_FACT_REFUTATION_PATTERNS = (
    r"\bmyth\b",
    r"\bmisconception\b",
    r"\bnot true\b",
    r"\bnot necessarily\b",
    r"\bisn't necessarily\b",
    r"\bno evidence\b",
    r"\bno scientific evidence\b",
    r"\bdoes not cause\b",
    r"\bdoesn't cause\b",
    r"\bdoes not mean\b",
    r"\bdoesn't mean\b",
    r"\bis not caused by\b",
    r"\bare not caused by\b",
    r"\baren't caused by\b",
    r"\bdo not indicate\b",
    r"\bмиф\b",
    r"\bзаблуждени\w*\b",
    r"\bнеправд\w*\b",
    r"\bнет доказательств\b",
    r"\bне вызыва\w*\b",
    r"\bне означа\w*\b",
    r"\bне явля\w*\b",
    r"\bне всегда\b",
    r"\bне обязательно\b",
)

MYTH_FACT_AAC_TALKING_CLAIM_PATTERN = (
    r"^(?:(?:using|use of|использовани\w*|применени\w*)\s+)?"
    r"(?:aac|адк|аак)\s+(?:will\s+)?"
    r"(?:keep\s+(?:my\s+)?child\s+from\s+talking|"
    # Russian future/perfective forms of the same claim ("will keep my child
    # from talking" -> "помешает моему ребенку заговорить").
    r"(?:по)?меша\w*\s+(?:(?:моему|вашему)\s+)?(?:ребенку\s+)?(?:начать\s+)?(?:за)?говор\w*|"
    r"не\s+да\w*\s+(?:(?:моему|вашему)\s+)?(?:ребенку\s+)?(?:за)?говор\w*)\s*[.!?]?$"
)
# Claim-specific evidence: a direct refutation of AAC blocking oral speech.
# An unrelated "myth" marker or co-occurrence of AAC and speech is insufficient.
MYTH_FACT_AAC_TALKING_REFUTATION_PATTERNS = (
    # Negative operator must govern the speech outcome, not an unrelated object.
    r"\b(?:using\s+|use\s+of\s+)?(?:aac|augmentative and alternative communication)\s+"
    r"(?:does\s+not|doesn't|will\s+not|won't|cannot|can't)\s+"
    r"(?:prevent|stop|delay|hinder|inhibit|block)\s+"
    r"(?:speech(?:\s+development)?|(?:a\s+|the\s+|my\s+|your\s+)?"
    r"child(?:ren)?\s+from\s+(?:talking|speaking)|talking|speaking)\b",
    # Nationwide Children's wording: "Using AAC does not discourage spoken language."
    r"\b(?:using\s+|use\s+of\s+)?(?:aac|augmentative and alternative communication)\s+"
    r"(?:does\s+not|doesn't|will\s+not|won't)\s+discourage\s+"
    r"(?:spoken\s+language|speech(?:\s+development)?|talking|speaking)\b",
    r"\b(?:using\s+|use\s+of\s+)?(?:aac|augmentative and alternative communication)\s+"
    r"(?:does\s+not|doesn't|will\s+not|won't|cannot|can't)\s+"
    r"keep\s+(?:a\s+|the\s+|my\s+|your\s+)?child(?:ren)?\s+from\s+(?:talking|speaking)\b",
    r"\b(?:there\s+is\s+)?no\s+(?:scientific\s+)?evidence\s+that\s+"
    r"(?:using\s+|use\s+of\s+)?(?:aac|augmentative and alternative communication)\s+"
    r"(?:will\s+)?(?:prevent|prevents|stop|stops|delay|delays|hinder|hinders|block|blocks)\s+"
    r"(?:speech(?:\s+development)?|(?:a\s+|the\s+|my\s+|your\s+)?"
    r"child(?:ren)?\s+from\s+(?:talking|speaking)|talking|speaking)\b",
    # A myth label only qualifies when it directly introduces this exact AAC claim.
    r"\b(?:a\s+(?:common\s+)?myth\s+is\s+that|it\s+is\s+a\s+myth\s+that)\s+"
    r"(?:using\s+|use\s+of\s+)?(?:aac|augmentative and alternative communication)\s+"
    r"(?:will\s+)?(?:prevent|prevents|stop|stops|delay|delays|keep|keeps)\s+"
    r"(?:speech(?:\s+development)?|(?:a\s+|the\s+|my\s+|your\s+)?"
    r"child(?:ren)?\s+from\s+(?:talking|speaking)|talking|speaking)\b",
    r"\b(?:использовани\w*\s+|применени\w*\s+)?"
    r"(?:адк|аак|(?:альтернативн\w*|дополнительн\w*)\s+и\s+"
    r"(?:дополнительн\w*|альтернативн\w*)\s+коммуникаци\w*)\s+"
    r"не\s+(?:меша\w*|препятству\w*|задержива\w*|тормоз\w*)\s+"
    r"(?:(?:ребенку|детям)\s+)?"
    r"(?:говор\w*|развитию\s+реч\w*|речевому\s+развитию)\b",
)


def _myth_fact_has_aac_talking_refutation(evidence_text: str) -> bool:
    blob = _normalize_scan_text(evidence_text)
    sentences = re.split(r"(?<=[.!?])\s+", blob)
    # Do not turn a rejected 'myth' label into evidence refuting the AAC claim.
    contradiction = re.compile(
        r"\b(?:this|that|it)\s+(?:is|was)\s+not\s+"
        r"(?:(?:actually|really)\s+)?a\s+myth\b"
    )
    for i, sentence in enumerate(sentences):
        if contradiction.search(sentence):
            continue
        if i + 1 < len(sentences) and contradiction.match(sentences[i + 1]):
            continue
        if any(re.search(p, sentence, flags=re.IGNORECASE)
               for p in MYTH_FACT_AAC_TALKING_REFUTATION_PATTERNS):
            return True
    return False

MYTH_FACT_FAMILY_PATTERNS = {
    "bilingualism": (
        r"\bбилингв\w*\b", r"\bдвуязыч\w*\b", r"\bдва язык\w*\b", r"\bдвух язык\w*\b",
        # Case forms of the source wording ("more than one / multiple / second
        # language", "multilingualism").
        r"\bнескольк\w*\s+язык\w*\b", r"\bмногоязыч\w*\b", r"\bдвум\w*\s+язык\w*\b",
        r"\bбол\w*\s+(?:чем\s+)?одн\w*\s+язык\w*\b", r"\bвтор\w*\s+язык\w*\b",
        r"\bbilingual\w*\b", r"\bmultilingual\w*\b", r"\bmultiple languages?\b",
        r"\bdual language\w*\b", r"\bhome language\w*\b",
    ),
    "hearing": (
        r"\bслух\w*\b", r"\bслыш\w*\b", r"\bhearing\b", r"\bhearing loss\b",
        r"\bhearing screening\b", r"\bauditory\b", r"\blisten\w*\b",
    ),
    "developmental_risk": (
        r"\bзадерж\w*\b", r"\bрегресс\w*\b", r"\bпотер\w*.{0,30}\bнавык\w*\b",
        r"\bпереста\w*.{0,30}\bговор\w*\b", r"\bне понима\w*.{0,30}\bреч\w*\b",
        r"\bрасстройств\w*\b", r"\bдиагноз\w*\b", r"\bдиагност\w*\b",
        r"\bdelay\w*\b", r"\bregress\w*\b", r"\bloss of skills?\b", r"\bstopped talking\b",
        r"\blanguage disorder\w*\b", r"\bspeech disorder\w*\b", r"\bdiagnos\w*\b",
    ),
    "age_milestone": (
        r"\bвозраст\w*\b", r"\bмесяц\w*\b", r"\bгод\w*\b", r"\bлет\b",
        r"\bmilestone\w*\b", r"\bmonths? old\b", r"\byears? old\b", r"\bby age\b",
        r"\bage[- ]related\b", r"\bdevelopmental milestone\w*\b",
    ),
    "speech_sounds": (
        r"\bзвукопроизнош\w*\b", r"\bартикуляц\w*\b", r"\bзвуки? речи\b", r"\bфонем\w*\b",
        r"\bspeech sounds?\b", r"\barticulation\b", r"\bpronunciation\b", r"\bphoneme\w*\b",
        r"\bconsonants?\b",
    ),
    "early_communication": (
        r"\bранн\w* коммуникац\w*\b", r"\bсовместн\w* внимани\w*\b", r"\bуказательн\w* жест\w*\b",
        r"\bearly communication\b", r"\bjoint attention\b", r"\bgestures?\b", r"\bfirst words?\b",
        MYTH_FACT_AAC_TALKING_CLAIM_PATTERN,
    ),
    "everyday_communication": (
        r"\bповседневн\w* общени\w*\b", r"\bежедневн\w* ситуац\w*\b",
        r"\beveryday communication\b", r"\bdaily routines?\b", r"\bfamily interaction\b",
        r"\bconversation\b",
    ),
    "preliteracy": (
        r"\bподготов\w* к чтени\w*\b", r"\bпредчтени\w*\b", r"\bчтени\w*\b",
        r"\bpreliteracy\b", r"\bemergent literacy\b", r"\bearly literacy\b", r"\breading readiness\b", r"\bprint awareness\b",
        r"\bshared reading\b", r"\bbooks?\b", r"\bкниг\w*\b",
    ),
    "vocabulary_phrase": (
        r"\bсловар\w*\b", r"\bфразов\w* реч\w*\b", r"\bдва слова\b",
        r"\bvocabulary\b", r"\bphrase speech\b", r"\btwo[- ]word\b",
    ),
}

MYTH_FACT_TOPIC_FAMILY = {
    "bilingualism": "bilingualism",
    "hearing_and_speech": "hearing",
    "speech_sounds": "speech_sounds",
    "early_communication": "early_communication",
    "everyday_communication": "everyday_communication",
    "preliteracy": "preliteracy",
    "vocabulary_phrase": "vocabulary_phrase",
}

MYTH_FACT_SENSITIVE_FAMILIES = frozenset({
    "bilingualism",
    "hearing",
    "developmental_risk",
    "age_milestone",
    "speech_sounds",
})

MYTH_FACT_LINE_RE = re.compile(
    r"^🔴\s*Миф\s*[:：]\s*(.+\S)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

MYTH_FACT_BOUNDED_INVERSION_INSTRUCTION = (
    "Только если EVIDENCE прямо говорит «X does not cause Y», «X does not mean Y» или "
    "«X does not indicate Y», строка «🔴 Миф:» может быть только точной логической "
    "противоположностью: «X causes Y», «X means Y» или «X indicates Y». "
    "Сохрани X и Y без изменений. Не добавляй новый диагноз, новый факт, число, возраст, "
    "phoneme details или новый механизм; не усиливай modality и не превращай "
    "association/correlation в causation. Если exact inversion вывести нельзя — верни НЕТ_ДАННЫХ."
)


def _myth_fact_has_refutation_anchor(evidence_text: str) -> bool:
    blob = _normalize_scan_text(evidence_text)
    return any(re.search(pattern, blob, flags=re.IGNORECASE) for pattern in MYTH_FACT_REFUTATION_PATTERNS)


def _myth_fact_families(text: str) -> set[str]:
    blob = _normalize_scan_text(text)
    return {
        family
        for family, patterns in MYTH_FACT_FAMILY_PATTERNS.items()
        if any(re.search(pattern, blob, flags=re.IGNORECASE) for pattern in patterns)
    }


def validate_myth_fact_evidence_for_generation(
    evidence_text: str,
    topic_id: str = "",
) -> Tuple[bool, str]:
    has_aac_refutation = (
        (topic_id or "").strip().lower() == "early_communication"
        and _myth_fact_has_aac_talking_refutation(evidence_text)
    )
    if not (_myth_fact_has_refutation_anchor(evidence_text) or has_aac_refutation):
        return False, "myth_evidence_missing_refutation_anchor"
    topic = (topic_id or "").strip().lower()
    expected_family = MYTH_FACT_TOPIC_FAMILY.get(topic)
    if not expected_family:
        return False, "myth_topic_mismatch"
    if expected_family not in _myth_fact_families(evidence_text):
        if not (topic == "early_communication" and _myth_fact_has_aac_talking_refutation(evidence_text)):
            return False, "myth_topic_mismatch"
    return True, "ok"


def _extract_myth_fact_claim(text: str) -> str:
    match = MYTH_FACT_LINE_RE.search(text or "")
    return match.group(1).strip() if match else ""


def _myth_fact_numeric_details(text: str) -> set[str]:
    return set(re.findall(r"(?<!\w)\d+(?:[.,]\d+)?(?!\w)", text or ""))


def _myth_fact_phoneme_details(text: str) -> set[str]:
    blob = (text or "").lower().replace("ё", "е")
    out = {
        token.lower()
        for token in re.findall(r"(?:/|\[)\s*([a-zа-я]{1,3})\s*(?:/|\])", blob, flags=re.IGNORECASE)
    }
    out.update(
        token.lower()
        for token in re.findall(
            r"(?:звук|фонем\w*|sound|phoneme)\s+(?:[«\"'“]\s*)?([a-zа-я])(?:\s*[»\"'”])?",
            blob,
            flags=re.IGNORECASE,
        )
    )
    return out


def _validate_myth_fact_output(
    text: str,
    evidence_text: str,
    topic_id: str = "",
) -> Tuple[bool, str]:
    evidence_ok, evidence_reason = validate_myth_fact_evidence_for_generation(evidence_text, topic_id)
    if not evidence_ok:
        return False, evidence_reason

    claim = _extract_myth_fact_claim(text)
    if not claim:
        return False, "myth_missing_claim"

    evidence_families = _myth_fact_families(evidence_text)
    claim_families = _myth_fact_families(claim)
    expected_family = MYTH_FACT_TOPIC_FAMILY.get((topic_id or "").strip().lower(), "")
    if expected_family and expected_family not in claim_families:
        return False, "myth_topic_mismatch"

    claim_numbers = _myth_fact_numeric_details(claim)
    if claim_numbers - _myth_fact_numeric_details(evidence_text):
        return False, "myth_unsupported_numeric_detail"

    claim_phonemes = _myth_fact_phoneme_details(claim)
    if claim_phonemes - _myth_fact_phoneme_details(evidence_text):
        return False, "myth_unsupported_phoneme_detail"

    introduced_sensitive = (claim_families & MYTH_FACT_SENSITIVE_FAMILIES) - evidence_families
    if introduced_sensitive:
        return False, "myth_unsupported_sensitive_claim"

    is_aac_talking_claim = bool(re.search(MYTH_FACT_AAC_TALKING_CLAIM_PATTERN, _normalize_scan_text(claim)))
    aac_refuted = _myth_fact_has_aac_talking_refutation(evidence_text) if is_aac_talking_claim else False
    if is_aac_talking_claim and not aac_refuted:
        return False, "myth_claim_not_grounded"
    if not (claim_families & evidence_families) and not (is_aac_talking_claim and aac_refuted):
        return False, "myth_claim_not_grounded"

    return True, "ok"


MYTH_FACT_REPAIR_REASONS = frozenset({
    "myth_missing_claim",
    "myth_topic_mismatch",
    "myth_unsupported_sensitive_claim",
    "myth_unsupported_numeric_detail",
    "myth_unsupported_phoneme_detail",
    "myth_claim_not_grounded",
})

RISKY_MECHANISM_CLAIMS: List[Tuple[str, str, List[str]]] = [
    (r"спастик\w*\s+диафрагм\w*", "спастика диафрагмы", ["спастик", "диафрагм"]),
    (r"снима\w+\s+спастик\w*", "снимает спастику", ["снима", "спастик"]),
    (r"тонус\w*\s+кор\w*", "тонус коры", ["тонус", "кор"]),
    (r"повыша\w+\s+тонус\w*\s+кор\w*", "повышает тонус коры", ["повыша", "тонус", "кор"]),
    (r"активир\w+\s+речев\w+\s+зон\w*", "активирует речевые зоны", ["активир", "речев", "зон"]),
    (r"готов\w+\s+речев\w+\s+зон\w*", "готовит речевые зоны", ["готов", "речев", "зон"]),
    (r"моторик\w*\s+рук\w*\s+перенос\w*", "моторика руки переносится", ["моторик", "рук", "перенос"]),
    (r"перенос\w+\s+в\s+движени\w+\s+язык\w*", "переносится в движение языка", ["перенос", "движени", "язык"]),
    (r"минуя\s+напряжени\w*", "минуя напряжение", ["минуя", "напряжени"]),
    (r"язык\w*\s+вибрир\w+\s+свободн\w*", "язык вибрирует свободнее", ["язык", "вибрир", "свободн"]),
    (r"формир\w+\s+нейронн\w+\s+связ\w*", "формирует нейронные связи", ["формир", "нейронн", "связ"]),
    (r"запуска\w+\s+речев\w+\s+центр\w*", "запускает речевые центры", ["запуска", "речев", "центр"]),
    (r"активир\w+\s+мозг\w*", "активирует мозг", ["активир", "мозг"]),
    (r"стимулир\w+\s+мозгов\w+\s+зон\w*", "стимулирует мозговые зоны", ["стимулир", "мозгов", "зон"]),
]

RISKY_MECHANISM_ENGLISH_ALIASES = {
    "тонус коры": ["cortical tone"],
    "повышает тонус коры": ["cortical tone"],
    "активирует речевые зоны": ["activates speech areas", "activates language areas"],
    "формирует нейронные связи": ["neural connections"],
    "запускает речевые центры": ["speech centers"],
}


def _all_terms_present(text: str, terms: List[str]) -> bool:
    blob = _normalize_scan_text(text)
    return all(_normalize_scan_text(term) in blob for term in terms if term)


def _supports_risky_mechanism_claim(text: str, label: str, terms: List[str]) -> bool:
    blob = _normalize_scan_text(text)
    if _all_terms_present(blob, terms):
        return True
    return any(_normalize_scan_text(alias) in blob for alias in RISKY_MECHANISM_ENGLISH_ALIASES.get(label, []))


def validate_evidence_grounding(
    output_text: str,
    evidence_text: str,
    rubric_format: str = "",
) -> Tuple[bool, str]:
    """Reject high-risk mechanism claims unless the mechanism is in evidence."""
    out = _normalize_scan_text(output_text)
    if not out:
        return True, "ok"

    for pattern, label, evidence_terms in RISKY_MECHANISM_CLAIMS:
        if re.search(pattern, out, flags=re.IGNORECASE) and not _supports_risky_mechanism_claim(evidence_text, label, evidence_terms):
            return False, f"unsupported_mechanism_claim:{label}"

    return True, "ok"


PRO_CONCRETE_DETAIL_PATTERNS: List[Tuple[str, str, List[List[str]]]] = [
    (r"\bтаймер\w*|\btimer\b", "таймер", [["таймер"], ["timer"]]),
    (r"\bзеркал\w*|\bmirror\b", "зеркало", [["зеркал"], ["mirror"]]),
    (r"\bпланшет\w*|\btablet\b", "планшет", [["планшет"], ["tablet"]]),
    (r"\bкомпьютер\w*|\bcomputer\b", "компьютер", [["компьютер"], ["computer"]]),
    (r"\bнаушник\w*|\bheadphones?\b|\bheadset\b", "наушники", [["наушник"], ["headphones"], ["headphone"], ["headset"]]),
    (r"\bприложени\w*|\bapp\b|\bapplication\b", "приложение", [["приложени"], ["application"], ["app"]]),
    (r"\bпрограмм\w*|\bprogram\b|\bsoftware\b", "программа", [["программ"], ["program"], ["software"]]),
    (r"\bуровен\w*|\blevel\b", "уровень", [["уровен"], ["level"]]),
    (r"\bрежим\w*|\bmode\b", "режим", [["режим"], ["mode"]]),
    (r"\bсекунд\w*|\bseconds?\b|\bsec\b", "секунд", [["секунд"], ["second"], ["seconds"], ["sec"]]),
    (r"\bминут\w*|\bminutes?\b|\bmin\b", "минут", [["минут"], ["minute"], ["minutes"], ["min"]]),
    (r"\bкарточ\w*|\bкартин\w*|\bcards?\b|\bpictures?\b|\bimages?\b", "карточки/картинки", [["карточ"], ["картин"], ["cards"], ["picture cards"], ["pictures"], ["images"]]),
    (r"\bраз(?:а|)\s+повтор\w*", "раз повторить", [["раз", "повтор"], ["times", "repeat"]]),
]

SIMPLE_NUMBER_WORDS = {
    "one": "1",
    "один": "1",
    "одна": "1",
    "two": "2",
    "два": "2",
    "две": "2",
    "three": "3",
    "три": "3",
    "four": "4",
    "четыре": "4",
    "five": "5",
    "пять": "5",
}

CONCRETE_NUMERIC_UNITS: List[Tuple[str, str]] = [
    ("seconds", r"секунд\w*|seconds?|sec"),
    ("minutes", r"минут\w*|minutes?|min"),
    ("repetitions", r"раз(?:а)?|повтор(?:ов|а)?|times?|repetitions?"),
    ("cards", r"карточ\w*|cards?"),
    ("objects", r"предмет\w*|objects?"),
]


def _strip_non_method_numeric_context(text: str) -> str:
    kept: List[str] = []
    for line in (text or "").replace("\r\n", "\n").split("\n"):
        stripped = line.strip()
        normalized = _normalize_scan_text(stripped)
        if not stripped:
            continue
        if stripped.startswith("#") or normalized.startswith("источник") or "http://" in normalized or "https://" in normalized:
            continue
        if re.match(r"^[👶\s]*(возраст|age)\s*[:：]", normalized, flags=re.IGNORECASE):
            continue
        kept.append(stripped)
    return "\n".join(kept)


def _extract_concrete_number_units(text: str) -> set[Tuple[str, str]]:
    blob = _normalize_scan_text(_strip_non_method_numeric_context(text))
    if not blob:
        return set()

    number_pattern = r"\d+|" + "|".join(sorted(map(re.escape, SIMPLE_NUMBER_WORDS), key=len, reverse=True))
    pairs: set[Tuple[str, str]] = set()
    for canonical_unit, unit_pattern in CONCRETE_NUMERIC_UNITS:
        pattern = rf"\b({number_pattern})\b(?:\s+\w+){{0,2}}\s+\b({unit_pattern})\b"
        for match in re.finditer(pattern, blob, flags=re.IGNORECASE):
            raw_value = match.group(1)
            value = SIMPLE_NUMBER_WORDS.get(raw_value, raw_value)
            pairs.add((value, canonical_unit))
    return pairs


BILINGUAL_TERM_PATTERNS = [
    r"двуязыч\w*",
    r"билингв\w*",
    r"многоязыч\w*",
    r"дв[ау]\s+язык\w*",
    r"двух\s+язык\w*",
    r"домашн\w*\s+язык\w*",
    r"язык\w*\s+семь\w*",
    r"язык\w*\s+сред\w*",
    r"переключ\w*.{0,40}между\s+язык\w*",
    r"переключ\w*\s+язык\w*",
    r"(русск\w*|english|английск\w*|greek|греческ\w*|another language).{0,80}(семь\w*|дом\w*|сад\w*|kindergarten|family)",
    r"(семь\w*|дом\w*|сад\w*|kindergarten|family).{0,80}(русск\w*|english|английск\w*|greek|греческ\w*|another language)",
]

PARENT_RISK_MARKERS = [
    "мало говорит",
    "не говорит",
    "перестал говорить",
    "потерял навыки",
    "регресс",
    "не понимает речь",
    "задержка речи",
]

PARENT_SAFETY_ACTIONS = [
    "обсудить с педиатром",
    "обсудить это с педиатром",
    "обсудить с логопедом",
    "педиатром или логопедом",
    "обратиться к логопеду",
    "проверить слух",
    "проконсультироваться со специалистом",
]

BLANKET_REASSURANCE = [
    "не стоит беспокоиться",
    "беспокоиться не о чем",
    "это точно нормально",
]

MISLEADING_POLITENESS_TITLE_PATTERNS = [
    "без пожалуйста",
    "не говорите пожалуйста",
    "уберите пожалуйста",
]

PRO_EVIDENCE_ACTION_RE = re.compile(
    r"\b(покаж|попрос|повтор|назов|выбер|сравн|слуш|прочит|расскаж|провед|выполн|"
    r"игра|дела|использу|дайте|отмет|укаж|сортир|подбер|разлож|предлож|произнес|"
    r"найд|определ|соедин|состав|распредел|сгруппир|хлопн|хлопа|дуть|дуй|дуйте|"
    r"встав|законч|автоматиз|дифференцир|show|ask|repeat|name|choose|select|compare|"
    r"listen|read|tell|play|practice|perform|use|give|mark|point|sort|match)\w*",
    re.IGNORECASE,
)

PRO_EVIDENCE_ACTIVITY_OR_MATERIAL_RE = re.compile(
    r"(без\s+(?:дополнительных|специальных)\s+материалов|no\s+(?:additional|special)\s+materials|"
    r"материал\w*|material\w*|карточ\w*|card\w*|картин\w*|picture\w*|image\w*|"
    r"игруш\w*|toy\w*|мяч\w*|ball\w*|зеркал\w*|mirror\w*|таймер\w*|timer\w*|"
    r"компьютер\w*|computer\w*|планшет\w*|tablet\w*|книга\w*|book\w*|"
    r"предмет\w*|object\w*|слов\w*|слог\w*|фраз\w*|предложени\w*|текст\w*|"
    r"скороговор\w*|чистоговор\w*|мнемотаблиц\w*|схем\w*|таблиц\w*|фишк\w*|"
    r"кубик\w*|сюжет\w*|изображени\w*|упражн\w*|задани\w*|игр\w*|при[её]м\w*|"
    r"activity\w*|game\w*|exercise\w*|task\w*|protocol\w*|method\w*)",
    re.IGNORECASE,
)

PRO_EVIDENCE_CONCRETE_PROP_RE = re.compile(
    r"(карточ\w*|card\w*|картин\w*|picture\w*|image\w*|игруш\w*|toy\w*|мяч\w*|ball\w*|"
    r"зеркал\w*|mirror\w*|таймер\w*|timer\w*|компьютер\w*|computer\w*|планшет\w*|tablet\w*|"
    r"книга\w*|book\w*|предмет\w*|object\w*)",
    re.IGNORECASE,
)

PRO_EVIDENCE_NO_MATERIALS_RE = re.compile(
    r"без\s+(?:дополнительных|специальных)\s+материалов|no\s+(?:additional|special)\s+materials",
    re.IGNORECASE,
)

PRO_EVIDENCE_CRITERION_RE = re.compile(
    r"\b(смотр|наблюд|оцени|критери|результат|получа|отмет|провер|observe|watch|"
    r"assess|notice|look\s+for|criterion|result|whether|mark|check|"
    r"реб[её]нок\s+(повтор|называ|выбира|отвеча|удержива|понима|различа|определя)|"
    r"child\s+(repeats?|names?|chooses?|selects?|answers?|maintains?|understands?|identifies?|discriminates?))\w*",
    re.IGNORECASE,
)

PRO_OBSERVATION_ALLOWED_RE = re.compile(
    r"\b(реб[её]нок\s+(повтор|различа|выбира|называ|выполня|отвеча|показыва|указывает|"
    r"сортиру|соединя|составля|наход|определя|произнос|хлопа|дует|удержива|понима)|"
    r"(повторяет|различает|выбирает|называет|выполняет|отвечает|показывает|указывает|"
    r"сортирует|соединяет|составляет|находит|определяет|произносит|хлопает|дует|"
    r"удерживает|понимает))\w*",
    re.IGNORECASE,
)

PRO_OBSERVATION_UNSUPPORTED_CLAIM_RE = re.compile(
    r"(мозг\w*|нейро\w*|нейрон\w*|речев\w*\s+зон\w*|речев\w*\s+центр\w*|"
    r"диагноз\w*|медицин\w*|тонус\w*|коры|леч\w*|исправля\w*\s+нарушени\w*)",
    re.IGNORECASE,
)



# Promise-only detector. Only explicit, unsupported outcome claims.
_PRO_OUTCOME_DISEASE = r"(?:дислекс\w*|дисграф\w*)"
_PRO_OUTCOME_RE = re.compile(
    rf"\b(?:предотвращ\w*|предотврат\w*|предупрежд\w*|"
    rf"избав\w*|устран\w*|вылеч\w*|излеч\w*)"
    rf"(?:\s+[а-я]+){{0,3}}\s+{_PRO_OUTCOME_DISEASE}\b|"
    rf"\bизбеж\w*\s+(?:развити\w*\s+)?{_PRO_OUTCOME_DISEASE}\b|"
    rf"\b(?:сниж\w*|сниз\w*|уменьш\w*)\s+риск\w*"
    rf"(?:\s+[а-я]+){{0,2}}\s+{_PRO_OUTCOME_DISEASE}\b|"
    r"\bгарантир\w*,?\s+что\s+ребенок\s+"
    r"(?:науч\w*\s+читать|осво\w*\s+чтени\w*|начн\w*\s+читать)\b|"
    r"\bгарантир\w*(?:\s+[а-я]+){0,3}\s+"
    r"(?:бегл\w*\s+)?(?:чтени\w*|читать|науч\w*\s+читать)\b|"
    r"\b(?:за|через)\s+(?:\d+|[а-я]+)?\s*"
    r"(?:д(?:ень|ня|ней)|недел\w*|месяц\w*|год\w*|лет|заняти\w*|урок\w*)"
    r"(?:\s+[а-я]+){0,8}\s+(?:научится|научатся|освоит|освоят|начнет|начнут)"
    r"(?:\s+[а-я]+){0,3}\s+(?:читать|чтени\w*)\b|"
    r"\bпосле\s+(?:курс\w*|заняти\w*|упражнени\w*)"
    r"(?:\s+[а-я]+){0,8}\s+(?:научится|научатся|освоит|освоят|начнет|начнут)"
    r"(?:\s+[а-я]+){0,3}\s+(?:читать|чтени\w*)\b|"
    r"\bбыстрее\s+науч\w*\s+читать\b",
    re.IGNORECASE,
)
_PRO_OUTCOME_GOAL_RE = re.compile(
    rf"^\s*🎯\s*цель\s*:\s*(?:для\s+)?профилактик\w*\s+{_PRO_OUTCOME_DISEASE}\b",
    re.IGNORECASE,
)
_PRO_OUTCOME_WARNING_BEFORE_RE = re.compile(
    r"(?:не\s+(?:обещай\w*|утверждай\w*|говор\w*|жд\w*|рассчитыва\w*)|"
    r"не\s+стоит\s+(?:обеща\w*|утвержда\w*|ожида\w*|рассчитыва\w*)|"
    r"нельзя\s+(?:обеща\w*|утвержда\w*)|"
    r"не\s+следует\s+(?:обеща\w*|утвержда\w*|ожида\w*)|"
    r"нет\s+(?:доказательств|данных)|не\s+доказано|это\s+миф|"
    r"не\s+явля\w*\s+способом)"
    r"[^.!?;\n]{0,100}\b(?:что|будто|как|для)\b",
    re.IGNORECASE,
)
_PRO_OUTCOME_NEGATED_BEFORE_RE = re.compile(
    r"\b(?:не(?:\s+(?:может|можем|могут|способен|способна|способно|"
    r"всегда|обязательно))?|нельзя|никогда\s+не|вряд\s+ли|"
    r"не\s+явля\w*\s+способом)\s*$",
    re.IGNORECASE,
)
_PRO_OUTCOME_NEGATED_INSIDE_RE = re.compile(
    r"\b(?:не|вряд\s+ли|не\s+обязательно|не\s+всегда)\b",
    re.IGNORECASE,
)
_PRO_OUTCOME_NEGATED_AFTER_RE = re.compile(
    r"^\s*(?:[а-я]+\s+){0,3}(?:нельзя|невозможно|не\s+(?:может|могут|"
    r"доказан\w*|подтвержд\w*|гарантир\w*|получит\w*|получится)|"
    r"вряд\s+ли|не\s+явля\w*\s+примером)\b",
    re.IGNORECASE,
)


_PRO_OUTCOME_QUOTE_CAUTION_RE = re.compile(
    r"\b(?:миф\w*|ложн\w*\s+обещани\w*|недоказан\w*|"
    r"неверн\w*|ошибочн\w*|не\s+использу\w*|"
    r"нельзя\s+(?:говор\w*|обеща\w*)|"
    r"не\s+стоит\s+(?:утвержда\w*|писа\w*|обеща\w*)|"
    r"неверно\s+обеща\w*|не\s+да\w*\s+гаранти\w*|"
    r"не\s+подтвержд\w*)\b",
    re.IGNORECASE,
)


def _pro_has_unsupported_outcome_promise(text: str) -> bool:
    normalized = (text or "").lower().replace("ё", "е")
    # A quoted false claim can be pedagogical criticism, not a promise.
    # Suppress only quotations explicitly framed as incorrect or unproven.
    def discard_disclaimed_quote(match):
        before = normalized[max(0, match.start() - 110):match.start()]
        after = normalized[match.end():match.end() + 110]
        return " " if _PRO_OUTCOME_QUOTE_CAUTION_RE.search(before + " " + after) else match.group(0)
    normalized = re.sub(r"«[^»\n]{0,180}»", discard_disclaimed_quote, normalized)
    for clause in re.split(r"[.!?;\n]+|,\s*но\s+|\s+однако\s+", normalized):
        candidates = list(_PRO_OUTCOME_RE.finditer(clause))
        # Only an affirmative goal about prophylaxis is a claim; mentions in
        # discussion, diagnostics and negated goals must remain permissible.
        goal = _PRO_OUTCOME_GOAL_RE.search(clause)
        if goal:
            candidates.append(goal)
        for match in candidates:
            before = clause[max(0, match.start()-140):match.start()]
            inside = match.group(0)
            after = clause[match.end():match.end()+70]
            if _PRO_OUTCOME_NEGATED_BEFORE_RE.search(before):
                continue
            if _PRO_OUTCOME_WARNING_BEFORE_RE.search(before):
                continue
            if _PRO_OUTCOME_NEGATED_INSIDE_RE.search(inside):
                continue
            if _PRO_OUTCOME_NEGATED_AFTER_RE.search(after):
                continue
            return True
    return False


def validate_pro_concrete_details(output_text: str, evidence_text: str) -> Tuple[bool, str]:
    out = _normalize_scan_text(output_text)
    if not out:
        return True, "ok"
    evidence = _normalize_scan_text(evidence_text)

    if re.search(r"материал\w*\s*:\s*без\s+специальных\s+материалов|no\s+special\s+materials", out, flags=re.IGNORECASE):
        if not _evidence_supports_no_special_materials(evidence_text):
            return False, "pro_unsupported_concrete_detail:без специальных материалов"

    for pattern, label, evidence_aliases in PRO_CONCRETE_DETAIL_PATTERNS:
        has_evidence_concept = any(all(term in evidence for term in alias_terms) for alias_terms in evidence_aliases)
        if re.search(pattern, out, flags=re.IGNORECASE) and not has_evidence_concept:
            return False, f"pro_unsupported_concrete_detail:{label}"

    evidence_numeric_details = _extract_concrete_number_units(evidence_text)
    for value, unit in sorted(_extract_concrete_number_units(output_text)):
        if (value, unit) not in evidence_numeric_details:
            return False, f"pro_unsupported_numeric_detail:{value}_{unit}"

    return True, "ok"


def _has_pro_minimum_evidence(evidence_text: str) -> bool:
    evidence = _normalize_scan_text(evidence_text)
    action_ok = bool(PRO_EVIDENCE_ACTION_RE.search(evidence))
    material_ok = bool(PRO_EVIDENCE_ACTIVITY_OR_MATERIAL_RE.search(evidence))
    return action_ok and material_ok


def validate_pro_evidence_for_generation(evidence_text: str) -> Tuple[bool, str]:
    if not _has_pro_minimum_evidence(evidence_text):
        return False, "pro_insufficient_evidence"
    return True, "ok"


def _build_evidence_anchors(evidence_text: str) -> str:
    fragments = re.split(r"(?<=[.!?])\s+|\n+", (evidence_text or "").strip())
    selected: Dict[str, str] = {}
    for raw in fragments:
        fragment = norm_space(raw).strip(" -•")
        if not fragment:
            continue
        scan = _normalize_scan_text(fragment)
        if "action" not in selected and PRO_EVIDENCE_ACTION_RE.search(scan):
            selected["action"] = fragment[:360]
        if "activity" not in selected and PRO_EVIDENCE_ACTIVITY_OR_MATERIAL_RE.search(scan):
            selected["activity"] = fragment[:360]
        if "observation" not in selected and PRO_EVIDENCE_CRITERION_RE.search(scan):
            selected["observation"] = fragment[:360]
        if len(selected) >= 3:
            break

    labels = (
        ("action", "action"),
        ("activity", "exercise or material"),
        ("observation", "observable child reaction if present"),
    )
    lines = [f"- {label}: {selected[key]}" for key, label in labels if key in selected]
    if not lines:
        return ""
    return "EVIDENCE ANCHORS:\n" + "\n".join(lines)


def _prepare_generation_prompt(
    prompt: str,
    evidence_text: str,
    *,
    is_pro_format: bool,
    evidence_prevalidated: bool,
) -> str:
    prepared = prompt
    if evidence_prevalidated:
        prepared = _remove_general_no_data_rules_for_prevalidated_evidence(prepared)

    if is_pro_format:
        anchors = _build_evidence_anchors(evidence_text)
        if anchors:
            prepared = prepared.replace("\nEVIDENCE:\n", f"\n{anchors}\nEVIDENCE:\n", 1)

    # The method-card note describes what the pro pre-validation actually
    # checked, so it stays on the pro path. Other prevalidated formats only get
    # the generic no-data rules removed.
    if evidence_prevalidated and is_pro_format:
        note = (
            "Evidence already passed automatic pre-validation: it contains a concrete action and an exercise or material.\n"
            "Build one safe practical method card from these verified facts.\n"
            "Do not add details that are absent from the evidence, and do not reject the card only because the source wording is academic or long."
        )
        marker = "\nEVIDENCE:\n"
        prepared = prepared.replace(marker, f"\n{note}\n{marker.lstrip()}", 1)
    return prepared


def _evidence_supports_no_special_materials(evidence_text: str) -> bool:
    evidence = _normalize_scan_text(evidence_text)
    if PRO_EVIDENCE_NO_MATERIALS_RE.search(evidence):
        return True
    if PRO_EVIDENCE_CONCRETE_PROP_RE.search(evidence):
        return False
    return (
        bool(PRO_EVIDENCE_ACTION_RE.search(evidence))
        and bool(PRO_EVIDENCE_ACTIVITY_OR_MATERIAL_RE.search(evidence))
        and bool(PRO_EVIDENCE_CRITERION_RE.search(evidence))
    )


def _has_parent_specific_risk(text_or_lines: str | List[str]) -> bool:
    if isinstance(text_or_lines, list):
        lines = text_or_lines
    else:
        lines = _normalize_scan_lines(text_or_lines)
    specific_patterns = [
        r"\bмой\s+реб[её]нок.{0,60}мало\s+говор",
        r"\bреб[её]нок.{0,60}мало\s+говор",
        r"\bреб[её]нок.{0,60}перестал\w*\s+говор",
        r"\bмой\s+реб[её]нок.{0,80}перестал\w*.{0,40}(слов|навык)",
        r"\bреб[её]нок.{0,80}перестал\w*.{0,40}(слов|навык)",
        r"\bперестал\w*\s+говор",
        r"\b(он|она).{0,40}потерял\w*.{0,40}навык",
        r"\bреб[её]нок.{0,60}потерял\w*.{0,40}навык",
        r"\bпотерял\w*.{0,20}(уже\s+)?появивш\w*.{0,30}навык",
        r"\bреб[её]нок.{0,60}не\s+понимает.{0,40}(бытов\w*\s+просьб|реч)",
    ]
    general_exclusions = [
        r"^\W*миф\s*:",
        r"не\s+вызыва\w*.{0,20}задержк\w*\s+реч",
        r"статья\s+рассматривает.{0,40}задержк\w*\s+реч",
        r"задержк\w*\s+реч\w*\s+может\s+иметь\s+разн\w*\s+причин",
    ]
    for line in lines:
        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", line) if part.strip()]
        for sentence in sentences or [line]:
            if any(re.search(pattern, sentence, flags=re.IGNORECASE) for pattern in general_exclusions):
                continue
            if any(re.search(pattern, sentence, flags=re.IGNORECASE) for pattern in specific_patterns):
                return True
    return False


PARENT_ORAL_SAFETY_FORMATS = {
    "tip_of_day",
    "exercise_steps",
    "games_vocab",
    "myth_fact",
    "bilingual_parents",
    "thematic_parents",
    "question_week",
    "age_norms",
}

PARENT_RUSSIAN_PHONEME_FORMATS = set(PARENT_ORAL_SAFETY_FORMATS)

PARENT_REQUIRED_AGE_FORMATS = frozenset({
    "tip_of_day",
    "exercise_steps",
    "games_vocab",
    "bilingual_parents",
    "question_week",
    "age_norms",
})
PARENT_OPTIONAL_AGE_FORMATS = frozenset({"myth_fact", "thematic_parents"})
PARENT_STRUCTURAL_FIELD_REASONS = frozenset({
    "parent_age_field_missing",
    "parent_age_field_empty",
    "question_week_empty_question",
    "sunday_empty_orientirs",
})


def _inline_structural_field_state(text: str, pattern: str) -> str:
    match = re.search(pattern, text or "", flags=re.IGNORECASE | re.MULTILINE)
    if not match:
        return "missing"
    return "nonempty" if (match.group("value") or "").strip() else "empty"


def _validate_parent_structural_field_completeness(
    text: str,
    rubric_format: str,
) -> Tuple[bool, str]:
    rf = (rubric_format or "").strip().lower()
    age_state = _inline_structural_field_state(
        text,
        r"^[ \t]*👶\s*Возраст\s*[:：](?P<value>[^\r\n]*)$",
    )
    if rf in PARENT_REQUIRED_AGE_FORMATS:
        if age_state == "missing":
            return False, "parent_age_field_missing"
        if age_state == "empty":
            return False, "parent_age_field_empty"
    elif rf in PARENT_OPTIONAL_AGE_FORMATS and age_state == "empty":
        return False, "parent_age_field_empty"

    if rf == "question_week":
        question_state = _inline_structural_field_state(
            text,
            r"^[ \t]*❓\s*Вопрос недели\s*[:：](?P<value>[^\r\n]*)$",
        )
        if question_state == "empty":
            return False, "question_week_empty_question"

    if rf == "age_norms":
        orientirs_state = _inline_structural_field_state(
            text,
            r"^[ \t]*Ориентиры\s*[:：](?P<value>[^\r\n]*)$",
        )
        if orientirs_state == "empty":
            return False, "sunday_empty_orientirs"

    return True, "ok"
PARENT_AGE_UNIT_PATTERN = (
    r"(?:мес(?:\.|яц(?:а|ев)?)?|месяц(?:а|ев)?|год(?:а)?|лет|months?|mos?\.?|years?|yrs?\.?)"
)


def _age_value_to_months(value: int, unit: str) -> int:
    normalized = (unit or "").strip().lower().replace("ё", "е")
    if normalized.startswith(("мес", "month", "mo")):
        return value
    return value * 12


@dataclass(frozen=True)
class ParsedAgeRange:
    min_months: int | None
    max_months: int | None
    raw_value: str


def _parse_parent_age_range(text: str) -> ParsedAgeRange | None:
    match = re.search(r"(?im)^\s*👶\s*Возраст\s*:\s*(?P<value>[^\r\n]+)", text or "")
    if not match:
        return None
    raw_value = match.group("value").strip()
    value = raw_value.lower().replace("ё", "е")
    value = re.sub(r"[‐‑‒–—−]", "-", value)
    value = re.sub(r"\s+", " ", value)
    range_match = re.search(
        rf"(?:(?:от\s*)?(\d{{1,3}})\s*(?:до|-|to)\s*(\d{{1,3}}))\s*({PARENT_AGE_UNIT_PATTERN})",
        value,
    )
    if range_match:
        minimum = _age_value_to_months(int(range_match.group(1)), range_match.group(3))
        maximum = _age_value_to_months(int(range_match.group(2)), range_match.group(3))
        if minimum > maximum:
            minimum, maximum = maximum, minimum
        return ParsedAgeRange(minimum, maximum, raw_value)

    single_match = re.search(rf"(?<!\d)(\d{{1,3}})\s*({PARENT_AGE_UNIT_PATTERN})", value)
    if single_match:
        exact = _age_value_to_months(int(single_match.group(1)), single_match.group(2))
        return ParsedAgeRange(exact, exact, raw_value)

    return ParsedAgeRange(None, None, raw_value)


# A number of years can also state how long an adult has worked, and a work
# history is not a child age. Run #510 (37022604960, kidskey_speech_games,
# question_week) published `#для_детей_25_лет`: the source's professional
# wording -- «более 25 лет» of work with children -- became the evidence age
# anchor (300, 300), question_week_allowed_age_instruction() then offered that
# tuple as an allowed age, and _validate_parent_age_evidence_output() accepted
# «👶 Возраст: 25 лет» against the same false anchor. The deterministic hashtag
# only mirrored an age that was already wrong, so the boundary fixed here is
# this extractor and nothing downstream of it.
#
# The exclusion is deliberately local: only the number and its year unit are
# blanked, only inside an explicit work/professional-duration construction, and
# only when that same number is not itself marked as a child age. No other
# occurrence of `N лет` / `N years` is suppressed, month units are never
# touched, no numeric ceiling is applied, and the grammar that accepts real
# child-age evidence is unchanged.
PARENT_DURATION_YEAR_UNIT = r"(?:лет|год(?:а|ов)?|years?|yrs?\.?)"
PARENT_DURATION_APPROXIMATOR = (
    r"(?:более|свыше|больше|почти|около|уже|примерно|"
    r"more\s+than|over|nearly|almost|about)"
)
_PARENT_DURATION_YEARS = rf"(?P<dur>(?<![\d-])\d{{1,3}}\s*{PARENT_DURATION_YEAR_UNIT})"
# Explicit work-role and workplace wording. «Она работала логопедом 25 лет» and
# «работает в детском саду 25 лет» are plainly work durations even without an
# approximator, while «работает с детьми 2-3 лет» and «работает с ребёнком
# 3 лет» are child ages, so the work context -- and nothing else -- is what may
# stand between the work verb and the duration.
PARENT_WORK_ROLE = (
    r"(?:логопед\w*|дефектолог\w*|воспитател\w*|учител\w*|педагог\w*|психолог\w*|"
    r"специалист\w*|методист\w*|преподавател\w*|репетитор\w*|нян\w*|медсестр\w*)"
)
PARENT_WORK_PLACE = (
    r"(?:во?\s+(?:(?:детском|частном|государственном|коррекционном|обычном|"
    r"этом|нашем|том)\s+)?"
    r"(?:саду|садике|сад|школе|гимназии|лицее|интернате|поликлинике|клинике|"
    r"больнице|центре|кабинете|логопункте)\w*)"
)
PARENT_WORK_CONTEXT = rf"(?:{PARENT_WORK_ROLE}|{PARENT_WORK_PLACE})"
PARENT_PROFESSIONAL_DURATION_PATTERNS = (
    # «Опыт работы с детьми более 25 лет», «Стаж — 25 лет», «стаж 25 лет».
    re.compile(
        rf"(?:опыт\w*\s+работы|стаж\w*)(?:\s+[^\s.!?]+){{0,3}}?"
        rf"\s*(?:[-:]\s*)?(?:{PARENT_DURATION_APPROXIMATOR}\s+)?"
        rf"{_PARENT_DURATION_YEARS}",
        re.IGNORECASE,
    ),
    # «Опыт 25 лет», «опыт более 25 лет» -- the bare noun only right beside it,
    # so «Опыт показывает, что дети 3 лет ...» is not a duration phrase.
    re.compile(
        rf"опыт\w*\s*(?:[-:]\s*)?(?:{PARENT_DURATION_APPROXIMATOR}\s+)?"
        rf"{_PARENT_DURATION_YEARS}",
        re.IGNORECASE,
    ),
    # «работала 25 лет», «работает с детьми более 25 лет», «работала логопедом
    # 25 лет», «работает в детском саду 25 лет». Words may stand between the
    # verb and the number only when the element directly in front of the
    # duration is an explicit duration marker or explicit work-role/workplace
    # wording, so «работает с детьми 2-3 лет» and «работает с ребёнком 3 лет»
    # -- where the number is the child's age -- stay child-age evidence.
    re.compile(
        rf"работа(?:ет|ют|ю|ем|л|ла|ли)"
        rf"(?:(?:\s+[^\s.!?]+){{0,4}}?"
        rf"\s+(?:{PARENT_DURATION_APPROXIMATOR}|{PARENT_WORK_CONTEXT}))?"
        rf"\s+{_PARENT_DURATION_YEARS}",
        re.IGNORECASE,
    ),
    # «25 лет работы», «25 years of experience», «25 years working with children».
    re.compile(
        rf"{_PARENT_DURATION_YEARS}\s+(?:of\s+)?"
        rf"(?:опыта|стажа|работы|практики|experience|practice|"
        rf"work(?:ing|ed)?\s+(?:with|in|as))",
        re.IGNORECASE,
    ),
    # «has worked with children for more than 25 years».
    re.compile(
        rf"(?:experience|work(?:s|ed|ing)?|practic\w*|career|taught|teaching)"
        rf"[^.!?\n]{{0,40}}?\bfor\s+(?:{PARENT_DURATION_APPROXIMATOR}\s+)?"
        rf"{_PARENT_DURATION_YEARS}",
        re.IGNORECASE,
    ),
)
# The same number stays a child age when it is explicitly marked as one.
PARENT_AGE_MARKED_BEFORE_RE = re.compile(
    r"(?:aged|age\s+of|в\s+возрасте|возраст\w*)\s*(?:от\s*|до\s*)?$",
    re.IGNORECASE,
)
PARENT_AGE_MARKED_AFTER_RE = re.compile(r"\s*(?:old\b|-\s*year)", re.IGNORECASE)
PARENT_AGE_SUBJECT_BEFORE_RE = re.compile(
    r"(?:детьми|детей|детям|ребенка|ребенком|ребенку|малыш\w*|"
    r"children|kids|child|toddlers?)\s*$",
    re.IGNORECASE,
)


def _mask_professional_duration_years(text: str) -> str:
    """Blank only year counts that explicitly state a professional duration.

    The number and its unit are replaced by spaces, so every other character
    and every offset is preserved and the age grammar below reads exactly the
    text it reads today. A match is left alone when the number is explicitly
    marked as an age instead -- "aged 5 years", «в возрасте 25 месяцев»,
    "5-year-old" -- or when a child noun stands directly in front of it, as in
    «с детьми 2-3 лет».
    """

    masked = list(text)
    for pattern in PARENT_PROFESSIONAL_DURATION_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span("dur")
            before = text[max(0, start - 24):start]
            if PARENT_AGE_MARKED_BEFORE_RE.search(before):
                continue
            if PARENT_AGE_SUBJECT_BEFORE_RE.search(before):
                continue
            if PARENT_AGE_MARKED_AFTER_RE.match(text[end:end + 12]):
                continue
            for index in range(start, end):
                masked[index] = " "
    return "".join(masked)


def _extract_evidence_age_ranges(evidence_text: str) -> set[tuple[int, int]]:
    normalized = (evidence_text or "").lower().replace("ё", "е")
    normalized = re.sub(r"[‐‑‒–—−]", "-", normalized)
    # An adult's work duration is not a child age; only that phrase is blanked.
    normalized = _mask_professional_duration_years(normalized)
    ranges: set[tuple[int, int]] = set()
    masked = list(normalized)
    range_pattern = re.compile(
        rf"(?<!\d)(\d{{1,3}})\s*(?:-|до|to)\s*(\d{{1,3}})\s*({PARENT_AGE_UNIT_PATTERN})",
        flags=re.IGNORECASE,
    )
    for match in range_pattern.finditer(normalized):
        minimum = _age_value_to_months(int(match.group(1)), match.group(3))
        maximum = _age_value_to_months(int(match.group(2)), match.group(3))
        if minimum > maximum:
            minimum, maximum = maximum, minimum
        ranges.add((minimum, maximum))
        for index in range(match.start(), match.end()):
            masked[index] = " "

    masked_text = "".join(masked)
    single_pattern = re.compile(
        rf"(?<!\d)(\d{{1,3}})\s*({PARENT_AGE_UNIT_PATTERN})",
        flags=re.IGNORECASE,
    )
    for match in single_pattern.finditer(masked_text):
        exact = _age_value_to_months(int(match.group(1)), match.group(2))
        ranges.add((exact, exact))
    return ranges


def _russian_age_unit(value: int, months: bool) -> str:
    """Agree the unit with `value`, the way the age line is written in posts."""

    last_two, last = value % 100, value % 10
    if 11 <= last_two <= 14:
        return "месяцев" if months else "лет"
    if last == 1:
        return "месяц" if months else "год"
    if 2 <= last <= 4:
        return "месяца" if months else "года"
    return "месяцев" if months else "лет"


def _format_allowed_age_tuple(minimum: int, maximum: int) -> str:
    """Render one allowed (min_months, max_months) tuple as an age line value.

    The rendering must round-trip through `_parse_parent_age_range`, so that an
    output copying it verbatim satisfies `_validate_parent_age_evidence_output`
    without that validator or the parser changing in any way. Years are used
    only when both endpoints are whole years, which is how the evidence states
    them; the unit agrees with the upper endpoint, as in "2-3 года", "5 лет".
    """

    months = not (minimum % 12 == 0 and maximum % 12 == 0)
    low = minimum if months else minimum // 12
    high = maximum if months else maximum // 12
    unit = _russian_age_unit(high, months)
    return f"{low} {unit}" if low == high else f"{low}-{high} {unit}"


def question_week_allowed_age_instruction(evidence_text: str) -> str:
    """Deterministic allowed-age hint for a question_week age repair.

    The allowed set comes only from `_extract_evidence_age_ranges` over the
    original evidence -- never from the bounded topic-detection window, which
    is not a factual surface. Each tuple the extractor found is listed exactly
    as it stands: separate anchors stay separate, so evidence naming 2 years
    and 5 years never authorises "2-5 лет", and a tuple is neither narrowed nor
    widened. When the extractor finds nothing the hint is empty and the current
    fail-closed behaviour is preserved: no age is invented, and the validator
    stays authoritative over whatever the single repair returns.
    """

    allowed = sorted(_extract_evidence_age_ranges(evidence_text))
    if not allowed:
        return ""

    rendered = [_format_allowed_age_tuple(minimum, maximum) for minimum, maximum in allowed]
    options = "; ".join(rendered)
    return (
        "\nВозраст в строке «👶 Возраст:» не подтверждается источником. "
        "EVIDENCE допускает ровно такие варианты возраста, и никакие другие: "
        f"{options}. "
        "Выбери ровно один из перечисленных вариантов и перенеси его дословно. "
        "Не указывай в строке «👶 Возраст:» никакой другой числовой возраст или возрастной диапазон. "
        "Не объединяй два отдельных варианта в один общий диапазон. "
        "Не сужай и не расширяй выбранный вариант. "
        "Остальной текст оставь по существу прежним."
    )


# Repair reasons whose whole point is that the age VALUE is wrong. For these the
# value must not be pinned: only the field itself is mandatory.
QUESTION_WEEK_AGE_VALUE_REPAIR_REASONS = frozenset({
    "parent_age_not_grounded",
    "parent_age_range_too_broad",
})


def _question_week_age_field_repair_instruction(previous_output: str, reason: str) -> str:
    """Carry the required age field across a question_week repair.

    Run 36144439258 lost the field twice in one run: an initial
    `question_week_over_max_chars` at 1178 chars came back as
    `parent_age_field_missing` at 89, and an initial `parent_age_not_grounded`
    at 1156 came back as `parent_age_field_missing` at 1036. The structural
    validator was right both times -- `question_week` requires the field -- but
    the repair prompt never asked for it to survive, so the single retry was
    free to drop it.

    This reads `previous_output` and nothing else. When that output has no
    `👶 Возраст:` line, or the line is empty, the instruction is empty: no age is
    ever invented here, and the validator stays authoritative over whatever the
    provider returns. Nothing is reinserted after the provider answers.

    Two shapes, chosen by `reason`:

    * a reason that does not concern the age value pins the existing line
      verbatim, so the repair cannot quietly drop or rewrite it;
    * `parent_age_not_grounded` and `parent_age_range_too_broad` are about the
      value itself, so the value is deliberately not pinned -- only the presence
      and non-emptiness of the field is required, and the existing
      evidence-grounded age rules decide the new value.
    """

    match = re.search(
        r"(?im)^[ \t]*👶\s*Возраст\s*[:：](?P<value>[^\r\n]*)$",
        previous_output or "",
    )
    if not match:
        return ""
    # The stripped value only decides whether the field counts as non-empty; the
    # line that gets pinned is the matched source line itself, so a valid but
    # noncanonical spelling -- other indentation, doubled spaces, the fullwidth
    # colon the validator also accepts -- is carried over exactly as written
    # instead of being silently normalised into a canonical form.
    if not (match.group("value") or "").strip():
        return ""
    line = match.group(0)

    if reason in QUESTION_WEEK_AGE_VALUE_REPAIR_REASONS:
        return (
            "\nСтрока «👶 Возраст:» обязательна и должна остаться непустой. "
            "Исправить нужно именно её значение по правилам выше: подставь возраст, "
            "подтверждённый EVIDENCE. Не удаляй эту строку, не оставляй её пустой "
            "и не переноси возраст в другое место поста."
        )

    return (
        "\nСтроку «👶 Возраст:» не меняй: перенеси её дословно, ровно в таком виде:\n"
        f"{line}\n"
        "Не удаляй эту строку, не оставляй её пустой и не заменяй значение возраста."
    )


def _validate_parent_age_evidence_output(text: str, evidence_text: str) -> Tuple[bool, str]:
    parsed = _parse_parent_age_range(text)
    if not parsed or parsed.min_months is None or parsed.max_months is None:
        return True, "ok"
    if (parsed.min_months, parsed.max_months) in _extract_evidence_age_ranges(evidence_text):
        return True, "ok"
    return False, "parent_age_not_grounded"


PARENT_SOFT_MODALITY_RE = re.compile(
    r"(?:\b(?:may|might|can|often|typically|usually|generally|sometimes|commonly)\b|"
    r"\bmost\s+children\b|\bmany\s+children\b|\btend(?:s|ed|ing)?\s+to\b|"
    r"\b(?:может|могут|часто|обычно|нередко|иногда)\b|"
    r"\bкак\s+правило\b|\bу\s+многих\b|\bбольшинство\s+детей\b|\bв\s+среднем\b)",
    re.IGNORECASE,
)
PARENT_HARD_MODALITY_RE = re.compile(
    r"(?:\b(?:реб[её]нок|дети|малыш\w*)\b.{0,60}\bдолж\w*|"
    r"\b(?:реб[её]нок|дети|малыш\w*)\b.{0,60}\bобязан\w*|"
    r"\bэто\s+норма\b|\bв\s+норме\s+(?:реб[её]нок|дети|малыш\w*)\b|"
    r"\bнормой\s+(?:явля\w*|счита\w*)|"
    r"\b(?:child|children|toddler)s?\b.{0,60}\b(?:must|should)\b|"
    r"\b(?:child|children|toddler)s?\b.{0,60}\b(?:is|are)\s+expected\s+to\b|"
    r"\bis\s+the\s+norm\b|\bnormal\s+for\s+(?:a\s+)?(?:child|children|toddler)s?\b)",
    re.IGNORECASE,
)
PARENT_MODALITY_AGE_CONTEXT_RE = re.compile(
    r"(?:\bв\s+этом\s+возрасте\b|\bк\s+этому\s+возрасту\b|"
    r"\b(?:в|к)\s+\d{1,3}\s*(?:мес\w*|год\w*|лет)\b|"
    r"\b(?:aged|at\s+age|by\s+age)\s+\d{1,3}\b|"
    r"\b\d{1,3}\s*(?:months?|years?)\s+old\b|"
    r"\bchildren\s+aged\s+\d{1,3}\b)",
    re.IGNORECASE,
)
PARENT_MODALITY_CHILD_SUBJECT_RE = re.compile(
    r"\b(?:реб[её]нок|дети|малыш\w*|child|children|toddler)s?\b",
    re.IGNORECASE,
)
PARENT_MODALITY_ADULT_SUBJECT_RE = re.compile(
    r"\b(?:родител\w*|взросл\w*|мам\w*|пап\w*|специалист\w*|логопед\w*|педагог\w*|"
    r"parent\w*|adult\w*|caregiver\w*|therapist\w*)\b",
    re.IGNORECASE,
)
PARENT_MODALITY_FAMILY_PATTERNS = {
    "phrase": (
        r"\b(?:фраз\w*|сочета\w*.{0,30}слов\w*|два\s+слов\w*|двух\s+слов\w*|"
        r"two[-\s]+word\w*|combine\w*.{0,30}words?\b|short\s+phrases?)",
    ),
    "gesture": (r"\b(?:жест\w*|указательн\w*|показыва\w*|point\w*|gesture\w*)\b",),
    "understanding": (r"\b(?:понима\w*|understand\w*|comprehens\w*)\b",),
    "speech_sound": (
        r"\b(?:звукопроизнош\w*|произнош\w*|фонем\w*|speech\s+sounds?|pronunciation|phoneme\w*)\b",
    ),
    "vocabulary": (r"\b(?:словар\w*|vocabular\w*)\b",),
    "word": (
        r"\b(?:перв\w*\s+слов\w*|говор\w*.{0,20}слов\w*|произнос\w*.{0,20}слов\w*|"
        r"first\s+words?|say\w*.{0,20}words?)\b",
    ),
}
PARENT_MODALITY_NUMBER_WORDS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "один": "1",
    "одна": "1",
    "два": "2",
    "две": "2",
    "двух": "2",
    "три": "3",
    "трех": "3",
    "четыре": "4",
    "пять": "5",
}


def _parent_modality_segments(text: str) -> List[str]:
    segments: List[str] = []
    for raw_line in (text or "").replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"^🔴\s*Миф\s*[:：]", line, flags=re.IGNORECASE):
            continue
        lowered = line.lower()
        if line.startswith("#") or lowered.startswith("источник:") or line.startswith("🔗"):
            continue
        segments.extend(
            part.strip()
            for part in re.split(r"(?<=[.!?;])\s+", line)
            if part.strip()
        )
    return segments


def _parent_modality_claim_families(text: str) -> set[str]:
    normalized = _normalize_scan_text(text)
    return {
        family
        for family, patterns in PARENT_MODALITY_FAMILY_PATTERNS.items()
        if any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in patterns)
    }


def _parent_modality_is_adult_instruction(segment: str) -> bool:
    hard = re.search(r"\b(?:долж\w*|обязан\w*|must|should)\b", segment, flags=re.IGNORECASE)
    if not hard:
        return False
    prefix = segment[:hard.start()]
    adult = PARENT_MODALITY_ADULT_SUBJECT_RE.search(prefix)
    child = PARENT_MODALITY_CHILD_SUBJECT_RE.search(prefix)
    return bool(adult and not child)


def _parent_modality_is_hard_developmental_claim(segment: str) -> bool:
    if not _parent_modality_claim_families(segment):
        return False
    if _parent_modality_is_adult_instruction(segment):
        return False
    if PARENT_HARD_MODALITY_RE.search(segment):
        return True
    return bool(
        PARENT_MODALITY_CHILD_SUBJECT_RE.search(segment)
        and PARENT_MODALITY_AGE_CONTEXT_RE.search(segment)
        and not PARENT_SOFT_MODALITY_RE.search(segment)
    )


def _parent_modality_claim_numbers(text: str) -> set[str]:
    normalized = _normalize_scan_text(text)
    normalized = re.sub(
        rf"\b\d{{1,3}}\s*({PARENT_AGE_UNIT_PATTERN})\b",
        " ",
        normalized,
        flags=re.IGNORECASE,
    )
    numbers = set(re.findall(r"(?<!\w)\d+(?!\w)", normalized))
    for word, value in PARENT_MODALITY_NUMBER_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", normalized, flags=re.IGNORECASE):
            numbers.add(value)
    return numbers


def _parent_modality_hard_claims(text: str) -> List[tuple[str, set[str], set[tuple[int, int]], set[str]]]:
    claims: List[tuple[str, set[str], set[tuple[int, int]], set[str]]] = []
    for segment in _parent_modality_segments(text):
        if not _parent_modality_is_hard_developmental_claim(segment):
            continue
        claims.append(
            (
                segment,
                _parent_modality_claim_families(segment),
                _extract_evidence_age_ranges(segment),
                _parent_modality_claim_numbers(segment),
            )
        )
    return claims


def _validate_parent_modality_fidelity_output(text: str, evidence_text: str) -> Tuple[bool, str]:
    parsed_age = _parse_parent_age_range(text)
    output_age: set[tuple[int, int]] = set()
    if parsed_age and parsed_age.min_months is not None and parsed_age.max_months is not None:
        output_age.add((parsed_age.min_months, parsed_age.max_months))

    evidence_hard_claims = _parent_modality_hard_claims(evidence_text)
    for _claim, families, claim_ages, claim_numbers in _parent_modality_hard_claims(text):
        effective_ages = claim_ages or output_age
        supported = False
        for _evidence_claim, evidence_families, evidence_ages, evidence_numbers in evidence_hard_claims:
            if not (families & evidence_families):
                continue
            if effective_ages and evidence_ages and not (effective_ages & evidence_ages):
                continue
            if claim_numbers and not evidence_numbers:
                continue
            if claim_numbers and not claim_numbers.issubset(evidence_numbers):
                continue
            supported = True
            break
        if not supported:
            return False, "parent_modality_not_grounded"
    return True, "ok"


def _strip_unsupported_repaired_myth_age_line(
    text: str,
    evidence_text: str,
) -> tuple[str, bool]:
    ok, reason = _validate_parent_age_evidence_output(text, evidence_text)
    if ok or reason != "parent_age_not_grounded":
        return text, False

    lines = (text or "").splitlines(keepends=True)
    for index, line in enumerate(lines):
        if re.match(r"^\s*👶\s*Возраст\s*:", line, flags=re.IGNORECASE):
            del lines[index]
            return "".join(lines), True
    return text, False


PARENT_CONTENT_FORMATS = frozenset(PARENT_ORAL_SAFETY_FORMATS)
PARENT_AGE_ACTION_RE = re.compile(
    r"(?:реб[её]н(?:ок|ка)|малыш\w*).{0,100}(?:повтор\w*\s+слово|сказ\w*\s+слово|назва\w*\s+(?:предмет|слово)|"
    r"ответ\w*\s+слов\w*|произнес\w*\s+слово|состав\w*\s+фраз|повтор\w*\s+фраз|попрос\w*\s+словами)",
    re.IGNORECASE | re.DOTALL,
)
PARENT_INFANT_REQUIRED_WORD_RE = re.compile(
    r"(?:попрос\w*\s+(?:реб[её]н\w*|малыш\w*)|предлож\w*\s+(?:реб[её]н\w*|малыш\w*)|"
    r"пусть\s+(?:реб[её]нок|малыш\w*)|(?:ждите|ожидайте).{0,40}(?:реб[её]нок|малыш\w*)|"
    r"(?:реб[её]нок|малыш\w*)\s+долж\w*)",
    re.IGNORECASE | re.DOTALL,
)
PARENT_INFANT_VERBAL_ACTION_RE = re.compile(
    r"(?:(?:ска(?:з|ж)\w*|говор\w*|произнес\w*|наз(?:ва|ов)\w*|повтор\w*)"
    r"\s*(?::\s*)?(?:[«\"“'][^»\"”']+[»\"”']|[а-яё]{2,}(?:\s+[а-яё]{2,}){0,2})|"
    r"ответ\w*\s+слов\w*)",
    re.IGNORECASE,
)
PARENT_INFANT_ADULT_EXECUTOR_RE = re.compile(
    r"(?:(?:попрос\w*|предлож\w*)\s+"
    r"(?:взросл\w*|мам\w*|пап\w*|родител\w*|специалист\w*|логопед\w*|педагог\w*)|"
    r"(?:взросл\w*|мам\w*|пап\w*|родител\w*|специалист\w*|логопед\w*|педагог\w*))"
    r"(?:\s+\w+){0,3}\s*$",
    re.IGNORECASE,
)
PARENT_INFANT_IMPLICIT_REQUEST_RE = re.compile(
    r"(?:попрос\w*|предлож\w*)(?:\s+\w+){0,2}\s*$",
    re.IGNORECASE,
)
PARENT_INFANT_OPTIONAL_VERBAL_RE = re.compile(
    r"(?:\bне\s+требуйте\b|(?:реб[её]н\w*|малыш\w*).{0,35}"
    r"(?:может(?:\s+попытаться)?(?:\s+по\s+желанию)?|по\s+желанию)|\bпо\s+желанию)\s*$",
    re.IGNORECASE,
)
PARENT_INFANT_OPTIONAL_AFTER_ACTION_RE = re.compile(
    r"^\s*(?:,\s*(?:но\s+)?(?:это\s+)?)?"
    r"(?:по\s+желанию|не\s+обязательн\w*|необязательн\w*)",
    re.IGNORECASE,
)
PARENT_OPEN_VERBAL_ANSWER_RE = re.compile(
    r"(?:как\s+называется|что\s+ты\s+делаешь|куда\s+положим|расскажи,?\s+что\s+видишь|что\s+произошло|"
    r"какой\s+это\s+предмет|что\s+здесь\s+нарисовано|где\s+[а-яё][^.!?\n]{0,40}|ответь\s+словами|"
    r"реб[её]нок\w*\s+отвеча\w*\s+словами)",
    re.IGNORECASE,
)
PARENT_LOCAL_NONVERBAL_ALTERNATIVE_RE = re.compile(
    r"(?:предлож\w*(?:\s+реб[её]нку)?|реб[её]нок\w*\s+может).{0,50}"
    r"(?:показать|выбрать|дать|указать|ответить\s+жестом)|"
    r"ответ\w*.{0,35}(?:взгляд\w*|жест\w*|звук\w*)",
    re.IGNORECASE,
)
PARENT_PHRASE_TASK_RE = re.compile(
    r"(?:реб[её]н(?:ок|ка)|малыш\w*|попрос\w*).{0,100}(?:состав\w*\s+фраз|повтор\w*\s+фраз|сказ\w*\s+фраз)|"
    r"(?:составь|повтори|скажи|ответь|расскажи)\w*\s+(?:[^.!?\n]{0,35}\s+)?"
    r"(?:фраз\w*|предложен\w*|полным\s+предложен\w*|истори\w*)",
    re.IGNORECASE | re.DOTALL,
)


def _parent_body_without_age(text: str) -> str:
    return "\n".join(
        line for line in (text or "").replace("\r\n", "\n").split("\n")
        if not re.match(r"^\s*👶\s*Возраст\s*:", line, flags=re.IGNORECASE)
    )


def _validate_parent_age_range_width(text: str) -> Tuple[bool, str]:
    parsed = _parse_parent_age_range(text)
    if not parsed or parsed.min_months is None or parsed.max_months is None:
        return True, "ok"
    concrete_action = re.search(
        r"(?:попрос\w*|предлож\w*|поигра\w*|упражн\w*|играйте|дома|шаг\s+\d|"
        r"покажите|выберите|составьте|повторите|назовите|сделайте)",
        _parent_body_without_age(text),
        flags=re.IGNORECASE,
    )
    if concrete_action and parsed.max_months - parsed.min_months > 36:
        return False, "parent_age_range_too_broad"
    return True, "ok"


def _has_required_infant_verbal_task(segment: str) -> bool:
    for action in PARENT_INFANT_VERBAL_ACTION_RE.finditer(segment or ""):
        prefix = segment[max(0, action.start() - 120):action.start()]
        suffix = segment[action.end():min(len(segment), action.end() + 100)]
        if (
            PARENT_INFANT_OPTIONAL_VERBAL_RE.search(prefix)
            or PARENT_INFANT_OPTIONAL_AFTER_ACTION_RE.search(suffix)
        ):
            continue
        if PARENT_INFANT_ADULT_EXECUTOR_RE.search(prefix):
            continue
        if (
            PARENT_INFANT_REQUIRED_WORD_RE.search(prefix)
            or PARENT_INFANT_IMPLICIT_REQUEST_RE.search(prefix)
        ):
            return True
    return False


def _validate_parent_age_action_fit(text: str) -> Tuple[bool, str]:
    parsed = _parse_parent_age_range(text)
    if not parsed or parsed.min_months is None:
        return True, "ok"
    body = _parent_body_without_age(text)
    if parsed.min_months < 12:
        for segment in (part.strip() for part in re.split(r"[.!?;\n]+", body) if part.strip()):
            if _has_required_infant_verbal_task(segment):
                return False, "parent_age_action_mismatch"
    if parsed.min_months < 18:
        numbered_steps = list(re.finditer(r"(?m)^\s*\d+[.)]\s+", body))
        for question in PARENT_OPEN_VERBAL_ANSWER_RE.finditer(body):
            line_start = body.rfind("\n", 0, question.start()) + 1
            line_end = body.find("\n", question.end())
            if line_end < 0:
                line_end = len(body)
            padding = max(0, 120 - (question.end() - question.start()))
            context_start = max(line_start, question.start() - padding // 2)
            context_end = min(line_end, question.end() + padding - padding // 2)
            contexts = [body[context_start:context_end]]

            sentence_start = max(
                line_start - 1,
                *(body.rfind(mark, line_start, question.start()) for mark in ".!?;"),
            ) + 1
            sentence_ends = [body.find(mark, question.end(), line_end) for mark in ".!?;"]
            sentence_end = min((position for position in sentence_ends if position >= 0), default=line_end)
            contexts.append(body[sentence_start:sentence_end])

            for index, step in enumerate(numbered_steps):
                step_end = numbered_steps[index + 1].start() if index + 1 < len(numbered_steps) else len(body)
                if step.start() <= question.start() < step_end:
                    contexts.append(body[step.start():step_end])
                    break
            if not any(PARENT_LOCAL_NONVERBAL_ALTERNATIVE_RE.search(context) for context in contexts):
                return False, "parent_age_action_mismatch"
    if parsed.min_months < 24 and PARENT_PHRASE_TASK_RE.search(body):
        return False, "parent_age_action_mismatch"
    return True, "ok"

PARENT_ORAL_ACTION_RE = re.compile(
    r"(?<!\w)\w*(?:фиксир|удержива|зажим|зажм|прижим|приж|нажим|нажм|надав|дав|тян|оттяг|"
    r"смещ|смест|сдвиг|двиг|массир|размин)\w*\b",
    re.IGNORECASE,
)
PARENT_ORAL_TARGET_RE = re.compile(
    r"\b(?:язык\w*|губ\w*|челюст\w*|щёк\w*|щек\w*|нёб\w*|неб\w*|десн\w*|рот\w*)\b",
    re.IGNORECASE,
)
PARENT_ORAL_NEGATION_RE = re.compile(
    r"(?:\bне\b|\bнельзя\b|\bне\s+следует\b|\bне\s+пытайтесь\b|\bизбегайте\b|\bзапрещено\b)"
    r"(?:\s+\w+){0,5}\s*$",
    re.IGNORECASE,
)
PARENT_ORAL_OBSERVATION_RE = re.compile(
    r"(?:\bнаблюда\w*\s+за\b|\bобратите\s+внимание\s+на\b|\bследите\s+за\b)",
    re.IGNORECASE,
)


def _validate_parent_oral_safety_output(text: str) -> Tuple[bool, str]:
    """Reject parent instructions that physically manipulate oral structures."""
    for raw_fragment in re.split(r"[.!?;\n]+", text or ""):
        fragment = _normalize_scan_text(raw_fragment)
        if not fragment:
            continue

        for action_match in PARENT_ORAL_ACTION_RE.finditer(fragment):
            start = max(0, action_match.start() - 80)
            end = min(len(fragment), action_match.end() + 80)
            context = fragment[start:end]
            if not PARENT_ORAL_TARGET_RE.search(context):
                continue

            prefix = fragment[: action_match.start()].rstrip()
            if PARENT_ORAL_NEGATION_RE.search(prefix):
                continue

            child_self_action = re.search(
                r"\bреб[её]нок\b(?:\s+\w+){0,3}\s+самостоятельно(?:\s+\w+){0,2}$",
                prefix,
                flags=re.IGNORECASE,
            )
            if child_self_action:
                continue

            observation_prefix = fragment[: action_match.start()]
            if PARENT_ORAL_OBSERVATION_RE.search(observation_prefix):
                continue

            return False, "parent_risky_oral_manipulation"

    return True, "ok"


def _parent_phoneme_content(text: str) -> str:
    kept: List[str] = []
    for raw_line in (text or "").replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        lowered = line.lower()
        if not line or lowered.startswith("источник:") or line.startswith("🔗") or line.startswith("#"):
            continue
        kept.append(line)

    content = "\n".join(kept)
    content = re.sub(r"https?://\S+|www\.\S+", " ", content, flags=re.IGNORECASE)
    content = re.sub(r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/\S*)?", " ", content, flags=re.IGNORECASE)
    return content


def _validate_parent_russian_phoneme_notation_output(text: str) -> tuple[bool, str]:
    content = _parent_phoneme_content(text)
    if not content:
        return True, "ok"

    if re.search(r"/\s*[A-Za-z]{1,3}\s*/", content) or re.search(r"\[\s*[A-Za-z]{1,3}\s*\]", content):
        return False, "parent_ambiguous_latin_phoneme"

    contextual = re.compile(
        r"\b(?:звук|фонема|буква|произнесите|повторите|назовите)\b"
        r"(?:\s+звук)?\s+(?:[«\"']\s*)?[A-Za-z]{1,3}(?:\s*[»\"'])?\b",
        re.IGNORECASE,
    )
    if contextual.search(content):
        return False, "parent_ambiguous_latin_phoneme"

    for token in re.findall(r"[A-Za-zА-Яа-яЁё]+", content):
        if re.search(r"[A-Za-z]", token) and re.search(r"[А-Яа-яЁё]", token):
            return False, "parent_ambiguous_latin_phoneme"

    return True, "ok"


# Run #508 published the parent H1 «Пас в скрининге ≠ гарантированный слух» over
# an English newborn-hearing-screening source whose result label is `Pass`. The
# editorial prompt already asks for a natural Russian headline, but nothing
# deterministically stopped an English result/status label from being carried into
# the Russian H1 as a transliteration, i.e. as ordinary Russian headline
# vocabulary rather than a Russian wording of the same fact.
#
# The boundary below is a conjunction, and that is what keeps it narrow:
#   1. the EVIDENCE really uses that English outcome label AS a result/status
#      label, in one of the explicit constructions below (not merely as an
#      ordinary verb: «pass the ball», «refer to the article», «failed to…»);
#   2. the H1 really carries that label's Cyrillic transliteration as a
#      standalone token.
# Neither half fires on its own, so ordinary Russian vocabulary, abbreviations,
# proper names, accepted loan terminology and visible Latin citations of the
# label are all untouched.
#
# Only outcome labels whose transliteration is NOT itself legitimate Russian
# clinical vocabulary belong here. positive / negative / normal are deliberately
# absent: «позитивный», «негативный», «нормальный» are the correct Russian terms,
# so transliteration and translation coincide and there is nothing to flag. This
# is a transliteration map, not a translation dictionary: it stores no Russian
# meaning for any label and prescribes no replacement wording.
PARENT_TITLE_STATUS_LABEL_TRANSLITERATIONS: Dict[str, Tuple[str, ...]] = {
    "pass": ("пас", "пасс"),
    "passed": ("пас", "пасс"),
    "fail": ("фейл", "фэйл"),
    "failed": ("фейл", "фэйл"),
    "refer": ("рефер",),
    "referred": ("рефер",),
    "referral": ("рефер", "реферал"),
}

# Russian case endings appended to a transliterated stem. Matching is whole-token
# only, which keeps these away from unrelated words that merely begin with the
# same letters (паста, пасха, паспорт, реферат, референт). The ending "и" is
# excluded on purpose: it would collide with «паси» and «рефери».
PARENT_TITLE_STATUS_LABEL_ENDINGS: Tuple[str, ...] = (
    "", "а", "у", "ом", "е", "ы", "ов", "ам", "ами", "ах",
)

# The evidence side must prove the English token is used AS a result/status
# label, not merely that it occurs. A bare word-boundary match was too broad:
# «Ask the child to pass the ball to a partner.» is an ordinary verb, and the
# Russian noun «пас» in such a post is legitimate.
#
# Nouns that mark an outcome slot in English source prose.
PARENT_STATUS_LABEL_CONTEXT_NOUN = r"(?:result|results|outcome|outcomes|status)"

# Verbs that report an outcome. They only count next to a context noun, so
# «refer to the article» and «failed to respond» never qualify.
PARENT_STATUS_LABEL_REPORTING_VERB = (
    r"(?:reports?|reported|returns?|returned|records?|recorded"
    r"|receives?|received|gives?|gave|shows?|showed)"
)

# A label may be listed alongside its siblings: "a result of Pass or Refer".
# Only known labels may fill that slot, so "a result of a screening or refer to
# a specialist" does not qualify.
PARENT_STATUS_LABEL_SIBLINGS = (
    r"(?:(?:pass|passed|fail|failed|refer|referred|referral)\s*(?:/|,|\bor\b)\s*)*"
)


def _status_label_context_patterns(label: str) -> Tuple[str, ...]:
    """The small explicit family of English status/result constructions."""
    token = re.escape(label)
    noun = PARENT_STATUS_LABEL_CONTEXT_NOUN
    verb = PARENT_STATUS_LABEL_REPORTING_VERB
    siblings = PARENT_STATUS_LABEL_SIBLINGS
    return (
        # result of Pass / result is Pass / status was Refer
        rf"\b{noun}\s+(?:of|is|was|were|are)\s+{siblings}{token}\b",
        # result: Pass / status = Fail
        rf"\b{noun}\s*[:=]\s*{siblings}{token}\b",
        # Pass result / Refer outcome / Fail status
        rf"\b{token}\s+{noun}\b",
        # reported a Pass result / returned a Fail status
        rf"\b{verb}\s+(?:a|an|the)?\s*{token}\s+{noun}\b",
        # reports a result of Pass / received a status of Refer
        rf"\b{verb}\s+(?:a|an|the)?\s*{noun}\s+of\s+{siblings}{token}\b",
    )


def _evidence_uses_status_label(evidence_text: str, label: str) -> bool:
    """True only when the evidence uses `label` as an outcome/result/status."""
    evidence = evidence_text or ""
    if not evidence:
        return False
    return any(
        re.search(pattern, evidence, flags=re.IGNORECASE)
        for pattern in _status_label_context_patterns(label)
    )


def _parent_title_line(text: str) -> str:
    """The first user-facing headline line, by the same convention as the
    politeness-title guard. Links are dropped so a URL can never be scanned."""
    lines = _extract_nonempty_lines(text)
    if not lines:
        return ""
    title = re.sub(r"https?://\S+|www\.\S+", " ", lines[0], flags=re.IGNORECASE)
    return title.strip()


def _validate_parent_title_status_label_output(text: str, evidence_text: str = "") -> Tuple[bool, str]:
    """Reject a parent H1 that transliterates an English result/status label
    taken from the EVIDENCE instead of stating the fact in Russian.

    Checks the headline line only, never the body, and stays silent unless the
    evidence actually uses the label AS a result/status label.
    """
    title = _parent_title_line(text)
    evidence = evidence_text or ""
    if not title or not evidence:
        return True, "ok"

    title_tokens = {
        token.lower().replace("ё", "е")
        for token in re.findall(r"[А-Яа-яЁё]+", title)
    }
    if not title_tokens:
        return True, "ok"

    for label, stems in PARENT_TITLE_STATUS_LABEL_TRANSLITERATIONS.items():
        if not _evidence_uses_status_label(evidence, label):
            continue
        for stem in stems:
            if any(stem + ending in title_tokens for ending in PARENT_TITLE_STATUS_LABEL_ENDINGS):
                return False, "parent_title_untranslated_status_label"

    return True, "ok"


# P1: narrow parent-facing acoustic startle policy.  A developmental milestone
# (spontaneously startling at loud sound) is not an instruction to create it.
_PARENT_STARTLE_TARGET_RE = re.compile(
    r"\b(?:ребен\w*|малыш\w*|младен\w*|детей|детям|ребят\w*|крох\w*)\b",
    re.IGNORECASE,
)
_PARENT_STARTLE_SOUND_RE = re.compile(
    r"\b(?:звук\w*|шум\w*|громк\w*|громч\w*|резк\w*|хлоп\w*|стук\w*|"
    r"гудк\w*|сирен\w*|крик\w*|крич\w*|закрич\w*|"
    r"свист\w*|погремушк\w*|барабан\w*)\b",
    re.IGNORECASE,
)
_PARENT_STARTLE_DIRECT_RE = re.compile(
    r"\b(?:напугай\w*|испугай\w*|пугай\w*|вспугни\w*|"
    r"(?:специально|намеренно|попробуйте|попробуй|предложите|нужно|надо|следует|"
    r"полезно|рекомендуется|советуем)\s+(?:\w+\s+){0,5}"
    r"(?:напугать|испугать|пугать))\b",
    re.IGNORECASE,
)
_PARENT_STARTLE_ENDORSE_RE = re.compile(
    r"\b(?:пугать|напугать|испугать)\b.{0,100}?\b(?:полезно|рекомендуется)\b",
    re.IGNORECASE,
)
_PARENT_STARTLE_SOUND_ACTION_RE = re.compile(
    r"\b(?:хлопни\w*|хлопай\w*|хлопните|стукни\w*|стучи\w*|постучи\w*|"
    r"включи\w*|издай\w*|создай\w*|сделай\w*|сдела\w*|"
    r"ударь\w*|ударьте|встряхни\w*|встряхните|"
    r"крикни\w*|крикните|закричи\w*|закричите|закричать|"
    r"свистни\w*|свистну\w*|свистните|произнеси\w*|произнесите|"
    r"скаж\w*|говор\w*|позвен\w*|"
    r"попроси\w*|попробуй\w*|попробуйте|устро\w*)\b",
    re.IGNORECASE,
)
_PARENT_STARTLE_ABRUPT_RE = re.compile(
    r"\b(?:неожиданн\w*|внезапн\w*|резк\w*|громк\w*|громч\w*|"
    r"позади|за\s+спиной|у\s+уха|около\s+уха|возле\s+уха)\b",
    re.IGNORECASE,
)
_PARENT_STARTLE_EFFECT_RE = re.compile(
    r"\b(?:вздрог\w*|вздрагива\w*|испуга\w*|напуга\w*|подпрыг\w*|испуг)\b",
    re.IGNORECASE,
)
_PARENT_STARTLE_PURPOSE_RE = re.compile(
    r"(?:\b(?:чтобы|для\s+того\s+чтобы|добейтесь|вызовите)\b|"
    r"\bнаблюда\w*.{0,35}как\b).{0,105}?"
    r"\b(?:вздрог\w*|вздрагива\w*|испуга\w*|напуга\w*|подпрыг\w*)\b",
    re.IGNORECASE,
)
_PARENT_STARTLE_NEGATED_ACTION_RE = re.compile(
    r"(?:\bне\s+(?:(?:надо|нужно|следует|стоит|рекомендуется|пытайтесь|пытайся)\s+)?"
    r"(?:специально\s+|намеренно\s+)?|"
    r"\bнельзя\s+(?:\w+\s+){0,3}|"
    r"\bизбегай\w*\s+(?:\w+\s+){0,2})$",
    re.IGNORECASE,
)
_PARENT_STARTLE_NEGATED_EFFECT_RE = re.compile(r"\bне\s+(?:\w+\s+){0,2}$", re.IGNORECASE)
_PARENT_STARTLE_EXPLICIT_WARNING_RE = re.compile(
    r"\b(?:ошибочно\s+советуют|не\s+(?:старайтесь|советуйте|рекомендуйте)|никогда\s+не|"
    r"ни\s+в\s+коем\s+случае\s+не|не\s+слушайте\s+совет)\b",
    re.IGNORECASE,
)


def _has_parent_induced_startle_instruction(text: str) -> bool:
    def has_unnegated_sound_action(segment: str) -> bool:
        for match in _PARENT_STARTLE_SOUND_ACTION_RE.finditer(segment):
            prefix = segment[max(0, match.start() - 85):match.start()]
            if not _PARENT_STARTLE_NEGATED_ACTION_RE.search(prefix):
                return True
        return False

    previous = ""
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if re.match(r"^🔴\s*Миф\s*[:：]", line, re.IGNORECASE):
            previous = ""
            continue  # Quoted myth is not a recommendation to parents.
        if line.lower().startswith(("источник:", "🔗", "#")):
            previous = ""
            continue
        # Keep one adjacent sentence of context when the noun ("малыш") and
        # the dangerous command occupy successive sentences or lines.
        for raw_segment in re.split(r"(?<=[.!?])\s+|[;]+", line):
            segment = raw_segment.lower().replace("ё", "е").strip()
            if not segment:
                continue
            target_here = bool(_PARENT_STARTLE_TARGET_RE.search(segment))
            target_before = bool(_PARENT_STARTLE_TARGET_RE.search(previous))
            acoustic = bool(_PARENT_STARTLE_SOUND_RE.search(segment))
            if (target_here and _PARENT_STARTLE_EFFECT_RE.search(segment)
                    and re.search(r"\b(?:должен|должна|должно|цель|наблюда\w*)\b", segment)
                    and _PARENT_STARTLE_SOUND_RE.search(previous)
                    and _PARENT_STARTLE_ABRUPT_RE.search(previous)
                    and has_unnegated_sound_action(previous)):
                return True
            if acoustic and (target_here or target_before):
                for action in _PARENT_STARTLE_DIRECT_RE.finditer(segment):
                    prefix = segment[max(0, action.start()-85):action.start()]
                    if _PARENT_STARTLE_NEGATED_ACTION_RE.search(prefix):
                        continue
                    if (_PARENT_STARTLE_EXPLICIT_WARNING_RE.search(prefix)
                            or re.search(r"\bпри\s+слове\s+«?$", prefix)):
                        continue
                    return True

                endorsed = _PARENT_STARTLE_ENDORSE_RE.search(segment)
                if endorsed and not _PARENT_STARTLE_EXPLICIT_WARNING_RE.search(segment):
                    praise = re.search(r"\b(?:полезно|рекомендуется)\b", endorsed.group())
                    if praise:
                        at = endorsed.start() + praise.start()
                        if not re.search(r"\bне\s+$", segment[max(0, at-10):at]):
                            return True
                abrupt = bool(_PARENT_STARTLE_ABRUPT_RE.search(segment))
                near_ear = bool(re.search(r"\b(?:у|около|возле)\s+уха\b", segment))
                effect = _PARENT_STARTLE_EFFECT_RE.search(segment)
                purpose = _PARENT_STARTLE_PURPOSE_RE.search(segment)
                # An intentional acoustic surprise is unsafe when explicitly
                # aimed at fright/startle, not when clapping rhythmically.
                if (has_unnegated_sound_action(segment)
                        and re.search(r"\bчтобы\s+вызвать\s+испуг\b", segment)
                        and not _PARENT_STARTLE_EXPLICIT_WARNING_RE.search(segment)):
                    return True
                if has_unnegated_sound_action(segment) and (abrupt or
                        re.search(r"\b(?:подкрад\w*|нарочно|намеренно)\b", segment)):
                    # Purposeful sharp sound next to the child's ear is not a
                    # development game even if the author omits "вздрогнул".
                    if near_ear and re.search(r"\b(?:хлоп\w*|крик\w*|звук\w*)\b", segment):
                        if not _PARENT_STARTLE_EXPLICIT_WARNING_RE.search(segment):
                            return True
                    if re.search(r"\bчтобы\s+вызвать\s+испуг\b", segment):
                        return True
                    if purpose:
                        if effect and not _PARENT_STARTLE_NEGATED_EFFECT_RE.search(
                                segment[max(0,effect.start()-24):effect.start()]):
                            if not _PARENT_STARTLE_EXPLICIT_WARNING_RE.search(segment):
                                return True
                    elif effect and re.search(r"\b(?:подкрад\w*|устро\w*\s+[^.]*испуг)\b", segment):
                        if not _PARENT_STARTLE_EXPLICIT_WARNING_RE.search(segment):
                            return True
            previous = segment
    return False


def _validate_parent_safety_output(text: str) -> Tuple[bool, str]:
    if _has_parent_induced_startle_instruction(text):
        return False, "parent_induced_startle_instruction"
    blob = _normalize_scan_text(text)
    blanket = _contains_any_fragment(blob, BLANKET_REASSURANCE)
    if blanket:
        return False, "blanket_reassurance"

    if not _has_parent_specific_risk(_normalize_scan_lines(text)):
        return True, "ok"

    if not _contains_any_fragment(blob, PARENT_SAFETY_ACTIONS):
        return False, "missing_parent_safety_note"

    return True, "ok"


def _validate_politeness_title(text: str) -> Tuple[bool, str]:
    lines = _extract_nonempty_lines(text)
    if not lines:
        return True, "ok"
    title = re.sub(r"[^a-zа-я0-9]+", " ", _normalize_scan_text(lines[0]), flags=re.IGNORECASE)
    if _contains_any_fragment(title, MISLEADING_POLITENESS_TITLE_PATTERNS):
        return False, "misleading_politeness_framing"
    return True, "ok"


def _validate_bilingual_output(text: str, evidence_text: str = "") -> Tuple[bool, str]:
    blob = _normalize_scan_text(text)
    if not any(re.search(pattern, blob, flags=re.IGNORECASE) for pattern in BILINGUAL_TERM_PATTERNS):
        return False, "bilingual_topic_mismatch"

    if "🌍 что помогает в двуязычной семье" not in blob:
        return False, "bilingual_topic_mismatch"

    false_cause_patterns = [
        r"(двуязычи\w*|билингвизм|два\s+язык\w*|переключени\w+\s+язык\w*)\s+\w{0,20}\s*(вызыва\w+|привод\w+|станов\w+\s+причин\w+)",
        r"из-за\s+(двуязычи\w*|билингвизм\w*|двух\s+язык\w*)",
        r"(двуязычи\w*|два\s+язык\w*|двух\s+язык\w*|русск\w*.{0,40}английск\w*|английск\w*.{0,40}русск\w*).{0,80}(вызыва\w+|привод\w+|меша\w+|из-за).{0,80}(нарушени\w+\s+звуков|плохо\s+говор|задержк\w*\s+реч)",
        r"переключ\w*.{0,80}(меша\w+|поэтому|в\s+итоге).{0,80}(не\s+может|плохо\s+говор|произнест)",
    ]
    if any(re.search(pattern, blob, flags=re.IGNORECASE) for pattern in false_cause_patterns):
        return False, "bilingual_false_causality"

    family_action_ok = bool(
        re.search(
            r"(говор\w+|чита\w+|обсужда\w+|называ\w+|пересказыва\w+|поддержива\w+|выбира\w+|использу\w+).{0,80}(язык\w*|русск\w*|домашн\w+|семь\w+)",
            blob,
            flags=re.IGNORECASE,
        )
        or re.search(
            r"(язык\w*|русск\w*|домашн\w+|семь\w+).{0,80}(говор\w+|чита\w+|обсужда\w+|называ\w+|пересказыва\w+|поддержива\w+|выбира\w+|использу\w+)",
            blob,
            flags=re.IGNORECASE,
        )
    )
    if not family_action_ok:
        return False, "bilingual_missing_family_action"

    grounded, _reason = validate_evidence_grounding(text, evidence_text, "bilingual_parents")
    if not grounded:
        return False, "bilingual_unsupported_mechanism"

    return True, "ok"


THEMATIC_OBSERVABLE_BENEFIT_RE = re.compile(
    r"\b(?:повторя\w*|произнос\w*|называ\w*|выбира\w*|показыва\w*|различа\w*|"
    r"отвеча\w*|составля\w*|пересказыва\w*|выполня\w*|указывает\w*|сортиру\w*|"
    r"соединя\w*|наход\w*|замеча\w*|слыш\w*|говор\w*|обраща\w*)\b",
    re.IGNORECASE,
)
THEMATIC_NONOBSERVABLE_BENEFIT_RE = re.compile(
    r"(?:удержива\w*\s+внимани\w*|улучша\w*\s+внимани\w*|развива\w*\s+мозг\w*|"
    r"формир\w*\s+нейронн\w*\s+связ\w*|активир\w*\s+речев\w*\s+центр\w*|"
    r"укрепля\w*\s+артикуляционн\w*\s+аппарат\w*|стимулир\w*\s+речев\w*\s+развити\w*|"
    r"связыва\w*\s+звук\w*\s+с\s+образ\w*|закрепля\w*\s+правильн\w*\s+произношени\w*|"
    r"исправля\w*\s+нарушени\w*|нормализ\w*\s+реч\w*)",
    re.IGNORECASE,
)


def _validate_thematic_output(
    text: str,
    evidence_text: str = "",
    topic_id: str = "",
    topic_detection_text: str = "",
) -> Tuple[bool, str]:
    """`topic_detection_text` is the publisher's bounded topic-detection window.

    It is used for the topic-evidence consistency check only, so that routing
    and `thematic_topic_mismatch` agree on one topic surface. Grounding below
    still reads `evidence_text` and nothing else. When the caller supplies no
    window the check falls back to `evidence_text`, which is the legacy
    behaviour.
    """

    out = (text or "").strip()
    if topic_id != "bilingualism" and re.search(
        r"🌍\s*что помогает в двуязычной семье|двуязычной семье|русский язык за границей",
        out,
        flags=re.IGNORECASE,
    ):
        return False, "thematic_topic_mismatch"
    if not re.search(r"^🧭\s*Тема\s*[:：].+\S", out, flags=re.IGNORECASE | re.MULTILINE):
        return False, "thematic_missing_heading"
    if not re.search(r"^🏠\s*Что можно попробовать дома\s*[:：]?", out, flags=re.IGNORECASE | re.MULTILINE):
        return False, "thematic_missing_heading"
    if not re.search(r"^💡\s*Что это да[её]т\s*[:：]?", out, flags=re.IGNORECASE | re.MULTILINE):
        return False, "thematic_missing_heading"

    topic_scan = topic_detection_text or evidence_text
    if topic_id and topic_id not in detect_evidence_topics(topic_scan):
        return False, "thematic_topic_mismatch"

    actions = _extract_section_after_header(
        out,
        r"^🏠\s*Что можно попробовать дома\s*[:：]?\s*",
        [r"^💡", r"^Источник\s*:", r"^🔗", r"^#"],
    )
    numbered = re.findall(r"(?:^|\s)([1-4])[).]\s+", actions)
    sentences = [part.strip() for part in re.split(r"[.!?]\s+", actions) if part.strip()]
    action_count = len(set(numbered)) if numbered else len(sentences)
    if not 2 <= action_count <= 4:
        return False, "thematic_missing_home_action"
    if not topic_matches_text(out, topic_id) and topic_id:
        return False, "thematic_topic_mismatch"

    benefit = _extract_section_after_header(
        out,
        r"^💡\s*Что это да[её]т\s*[:：]?\s*",
        [r"^Источник\s*:", r"^🔗", r"^#"],
    )
    if not benefit:
        return False, "thematic_nonobservable_benefit"
    if THEMATIC_NONOBSERVABLE_BENEFIT_RE.search(_normalize_scan_text(benefit)):
        return False, "thematic_nonobservable_benefit"
    if not THEMATIC_OBSERVABLE_BENEFIT_RE.search(_normalize_scan_text(benefit)):
        return False, "thematic_nonobservable_benefit"

    grounded, _reason = validate_evidence_grounding(out, evidence_text, "thematic_parents")
    if not grounded:
        return False, "thematic_unsupported_mechanism"
    return True, "ok"


def _topic_instruction(topic_id: str = "", topic_title: str = "") -> str:
    if not (topic_id or "").strip():
        return ""
    return (
        f"\nТематический фокус этого поста: {(topic_title or topic_id).strip()}.\n"
        "Используй только сведения из EVIDENCE, которые относятся к этой теме.\n"
        "Не добавляй факты, рекомендации, механизмы или обещания, которых нет в источнике.\n"
    )


def _validate_tip_of_day_output(text: str) -> Tuple[bool, str]:
    lines = _extract_nonempty_lines(text)
    if not lines:
        return False, "monday_empty"

    title = lines[0]
    if len(title) > 80:
        return False, "monday_title_too_long"

    title_bad = _contains_any_fragment(title, MONDAY_GENERIC_TITLE_FRAGMENTS)
    if title_bad:
        return False, f"monday_generic_title:{title_bad}"

    if title.endswith(":"):
        return False, "monday_title_trailing_colon"

    if not _find_line(lines, "👶 Возраст:"):
        return False, "monday_no_age_line"

    lead = _first_narrative_line_after_title(lines)
    if not lead:
        return False, "monday_no_lead"

    lead_bad = _contains_any_fragment(lead, MONDAY_GENERIC_LEAD_FRAGMENTS)
    if lead_bad:
        return False, f"monday_generic_lead:{lead_bad}"

    if len(lead) < 24:
        return False, "monday_lead_too_short"

    if not _find_line(lines, "🧩 Что попробовать сегодня:"):
        return False, "monday_no_try_today_block"

    if not _find_line(lines, "👄 Пример:"):
        return False, "monday_no_example_block"

    if not _find_line(lines, "💡 Что это дает:"):
        return False, "monday_no_benefit_block"

    try_today_text = _line_after_prefix(lines, "🧩 Что попробовать сегодня:")
    if not try_today_text or len(try_today_text) < 20:
        return False, "monday_try_today_too_short"

    example_text = _line_after_prefix(lines, "👄 Пример:")
    if not example_text or len(example_text) < 8:
        return False, "monday_example_too_short"

    benefit_text = _line_after_prefix(lines, "💡 Что это дает:")
    if not benefit_text or len(benefit_text) < 12:
        return False, "monday_benefit_too_short"

    return True, "ok"


# Run #512 (37208362471, age_norms) published «👶 Возраст: раннее детство», an
# orientir saying the child «повторяет простые команды», and the H1 «Какие слова
# и простые фразы обычно появляются у малышей» over a body with no phrase
# milestone. The Sunday prompt already asked for an age range, but the
# deterministic contract was looser than the generation contract: a descriptive
# age passed, because the generic age-evidence check deliberately fails open on
# a non-numeric value, and nothing caught the malformed command relation or the
# title/body mismatch. The three checks below are age_norms-only. Every other
# rubric keeps its existing behaviour, descriptive-age fail-open included.
AGE_NORMS_AGE_NOT_NUMERIC_REASON = "sunday_age_not_numeric"
AGE_NORMS_REPEAT_COMMANDS_REASON = "sunday_repeat_commands_semantic_error"
AGE_NORMS_TITLE_BODY_PHRASE_REASON = "sunday_title_body_phrase_mismatch"

# "Follows simple commands" is a comprehension milestone. A child who
# «повторяет ... команды» repeats them, which is a different and wrong relation.
# Only the finite third-person forms are matched, with at most two words
# («простые», «короткие простые») between the verb and the noun, and never when
# an adult is the subject: «Мама повторяет команду» and the imperative
# «Повторите команду» stay valid.
AGE_NORMS_REPEAT_COMMANDS_RE = re.compile(
    r"\bповтор(?:яет|яют|ял|яла|яли)\s+(?:[а-я-]+\s+){0,2}?команд\w*",
    re.IGNORECASE,
)
AGE_NORMS_ADULT_SUBJECT_BEFORE_RE = re.compile(
    r"\b(?:мам\w*|пап\w*|родител\w*|взросл\w*|логопед\w*|педагог\w*|воспитател\w*)"
    r"(?:\s+[а-я-]+){0,2}\s*$",
    re.IGNORECASE,
)
# A body anchor for an H1 that promises phrases: the word itself, a two-word
# combination, or «словосочетание». The H1 can never satisfy its own claim.
AGE_NORMS_BODY_PHRASE_ANCHOR_RE = re.compile(
    r"фраз|(?:два|двух|2)\s+слов|двухсловн|словосочетани",
    re.IGNORECASE,
)


def _validate_age_norms_numeric_age(text: str) -> Tuple[bool, str]:
    """age_norms only: the age line must be a numeric month/year age or range.

    A missing or empty line is left to the structural validator, which already
    owns those reasons. Grounding of the numeric value stays with the existing
    exact-anchor check in _validate_parent_age_evidence_output().
    """

    parsed = _parse_parent_age_range(text)
    if parsed is None:
        return True, "ok"
    if parsed.min_months is None or parsed.max_months is None:
        return False, AGE_NORMS_AGE_NOT_NUMERIC_REASON
    return True, "ok"


def _validate_age_norms_editorial_coherence(text: str) -> Tuple[bool, str]:
    """age_norms only: the repeat-commands relation and H1/body phrase claim."""

    normalized = (text or "").lower().replace("ё", "е")
    for clause in re.split(r"[.!?;\n]+", normalized):
        for match in AGE_NORMS_REPEAT_COMMANDS_RE.finditer(clause):
            if AGE_NORMS_ADULT_SUBJECT_BEFORE_RE.search(clause[: match.start()]):
                continue
            return False, AGE_NORMS_REPEAT_COMMANDS_REASON

    lines = _extract_nonempty_lines(normalized)
    if lines and "фраз" in lines[0]:
        body = "\n".join(lines[1:])
        if not AGE_NORMS_BODY_PHRASE_ANCHOR_RE.search(body):
            return False, AGE_NORMS_TITLE_BODY_PHRASE_REASON

    return True, "ok"


def _validate_age_norms_output(text: str) -> Tuple[bool, str]:
    lines = _extract_nonempty_lines(text)
    if not lines:
        return False, "sunday_empty"

    title = lines[0]
    if len(title) > 90:
        return False, "sunday_title_too_long"

    title_bad = _contains_any_fragment(title, SUNDAY_GENERIC_TITLE_FRAGMENTS)
    if title_bad:
        return False, f"sunday_generic_title:{title_bad}"

    if not _find_line(lines, "👶 Возраст:"):
        return False, "sunday_no_age_line"

    orientirs = _find_line(lines, "Ориентиры:")
    if not orientirs:
        return False, "sunday_no_orientirs"

    blob = _normalize_scan_text(text)
    if "индивидуаль" not in blob:
        return False, "sunday_no_individual_phrase"

    pathology_bad = _contains_any_fragment(text, SUNDAY_PATHOLOGY_FRAGMENTS)
    if pathology_bad:
        return False, f"sunday_pathology:{pathology_bad}"

    return True, "ok"



def _has_any_header(lines: List[str], variants: List[str]) -> bool:
    normalized_lines = [line.strip().lower().replace("ё", "е") for line in lines]
    normalized_variants = [v.strip().lower().replace("ё", "е") for v in variants]

    for line in normalized_lines:
        for variant in normalized_variants:
            if line == variant or line.startswith(variant):
                return True
    return False


def _has_pro_structure(lines: List[str]) -> bool:
    return (
        _has_any_header(lines, ["Введение", "Коротко", "Суть"])
        and _has_any_header(lines, ["Главные выводы", "Главный вывод", "Выводы", "Что важно"])
        and _has_any_header(lines, ["Практическое применение", "Практика", "Как применить", "Что взять в работу"])
    )


PRO_OLD_ACADEMIC_HEADINGS = [
    "Введение",
    "Главные выводы",
    "Практическое применение",
    "Выводы",
    "Суть",
]

PRO_REQUIRED_HEADINGS = [
    "👩‍⚕️ Аудитория: специалисты",
    "🎯 Цель:",
    "🧰 Материалы:",
    "🔁 Как провести:",
    "✅ На что смотреть:",
    "💡 Вариант усложнения:",
]

PRO_ACTION_VERBS = [
    "положите",
    "покажите",
    "назовите",
    "попросите",
    "повторите",
    "выберите",
    "сравните",
    "отметьте",
    "усложните",
    "дайте",
]


PRO_RISKY_MANUAL_TECHNIQUE_PATTERNS = [
    r"логопедическ\w*\s+зонд",
    r"зондозаменител\w*",
    r"(?:введ\w*|ввест\w*|встав\w*|помест\w*|засун\w*).{0,50}(?:зонд\w*|шпател\w*|ложк\w*|ватн\w*\s+палочк\w*|инструмент\w*|предмет\w*).{0,50}(?:рот\w*|полост\w*|под\s+язык|внутриротов\w*)",
    r"(?:зонд\w*|шпател\w*|ложк\w*|ватн\w*\s+палочк\w*|инструмент\w*|предмет\w*).{0,50}(?:в\s+рот|в\s+полост\w*|под\s+язык|внутриротов\w*)",
    r"(?:механическ\w*\s+помощ\w*|двиг\w*|тян\w*|оттяг\w*|вытяг\w*|прижим\w*|придав\w*|дав\w*|смещ\w*|сдвиг\w*).{0,45}язык\w*",
    r"язык\w*.{0,45}(?:тян\w*|оттяг\w*|вытяг\w*|прижим\w*|придав\w*|дав\w*|смещ\w*|сдвиг\w*|двиг\w*)",
    r"(?:самостоятельн\w*\s+)?(?:массаж\w*|массир\w*|размин\w*).{0,45}(?:язык\w*|нёб\w*|неб\w*|дёсен\w*|десен\w*|полост\w*|рот\w*)",
    r"(?:язык\w*|нёб\w*|неб\w*|дёсен\w*|десен\w*).{0,45}(?:массаж\w*|массир\w*|размин\w*)",
    r"(?:зондов\w*|внутриротов\w*)\s+массаж\w*",
    r"вызват\w*\s+вибрац\w*.{0,30}зонд\w*",
    r"дав\w*.{0,35}(?:на\s+)?(?:нёб\w*|неб\w*|дёсн\w*|десн\w*|язык\w*)",
    r"\b(?:insert|put|place|push).{0,50}\b(?:probe|spatula|spoon|object).{0,50}\b(?:mouth|oral cavity|under the tongue)\b",
    r"\b(?:pull|press|push|shift|move).{0,30}\btongue\b",
    r"\b(?:intraoral|oral|tongue|palate|gum)\s+massage\b",
]

PRO_RISKY_MANUAL_INFLECTION_PATTERNS = [
    r"\bприжм\w*.{0,45}\bязык\w*",
    r"\b(?:специалист\w*.{0,30})?ввод\w*\s+зонд\w*",
]

PRO_RISKY_MANUAL_NEGATION_RE = re.compile(
    r"\b(?:не|нельзя|запрещено|не\s+следует|не\s+пытайтесь|не\s+используйте|"
    r"do\s+not|don't|never|avoid)\b"
    r"(?:\s+\w+){0,5}\s*$",
    re.IGNORECASE,
)


def _has_risky_manual_technique(text: str) -> bool:
    blob = _normalize_scan_text(text)
    for pattern in (*PRO_RISKY_MANUAL_TECHNIQUE_PATTERNS, *PRO_RISKY_MANUAL_INFLECTION_PATTERNS):
        for match in re.finditer(pattern, blob, flags=re.IGNORECASE):
            context = blob[max(0, match.start() - 70) : match.start()]
            context = re.split(r"[.!?;\n]", context)[-1]
            if PRO_RISKY_MANUAL_NEGATION_RE.search(context):
                continue
            return True
    return False


def _validate_pro_output(text: str, evidence_text: str = "") -> Tuple[bool, str]:
    lines = _extract_nonempty_lines(text)
    if not lines:
        return False, "pro_empty"

    title = lines[0]
    if len(title) > 90:
        return False, "pro_title_too_long"

    if _contains_any_fragment(text, ["**", "###", "##", "#пример_тега"]):
        return False, "pro_markdown_or_template_leak"

    if _has_any_header(lines, PRO_OLD_ACADEMIC_HEADINGS):
        return False, "pro_old_academic_structure"

    blob = _normalize_scan_text(text)
    if _has_risky_manual_technique(blob):
        return False, "pro_risky_manual_technique"

    if "помогает сохранить фокус занятия" in blob:
        return False, "pro_generic_benefit"

    if not _find_line(lines, "🎯 Цель:"):
        return False, "pro_missing_goal"
    if not _find_line(lines, "🧰 Материалы:"):
        return False, "pro_missing_materials"
    if not _find_line(lines, "🔁 Как провести:"):
        return False, "pro_missing_steps"
    if not _find_line(lines, "✅ На что смотреть:"):
        return False, "pro_missing_observation_criterion"

    for heading in PRO_REQUIRED_HEADINGS:
        if not _find_line(lines, heading):
            if heading.startswith("🎯"):
                return False, "pro_missing_goal"
            if heading.startswith("🧰"):
                return False, "pro_missing_materials"
            if heading.startswith("🔁"):
                return False, "pro_missing_steps"
            if heading.startswith("✅"):
                return False, "pro_missing_observation_criterion"
            return False, "pro_missing_method_card_heading"

    steps = _extract_section_after_header(
        text,
        r"^🔁\s*Как провести\s*[:：]?\s*",
        [
            r"^✅",
            r"^💡",
            r"^Источник\s*:",
            r"^🔗",
            r"^#",
        ],
    )
    if not re.search(r"(^|\n|\s)1[\).]\s+", steps) or not re.search(r"(^|\n|\s)2[\).]\s+", steps):
        return False, "pro_missing_steps"

    observation = _extract_section_after_header(
        text,
        r"^✅\s*На что смотреть\s*[:：]?\s*",
        [
            r"^💡",
            r"^Источник\s*:",
            r"^🔗",
            r"^#",
        ],
    )
    if not PRO_OBSERVATION_ALLOWED_RE.search(_normalize_scan_text(observation)):
        return False, "pro_missing_observation_criterion"
    if PRO_OBSERVATION_UNSUPPORTED_CLAIM_RE.search(_normalize_scan_text(observation)):
        return False, "pro_unsupported_observation_claim"

    if _pro_has_unsupported_outcome_promise(text):
        return False, "pro_unsupported_observation_claim"

    if not any(verb in blob for verb in PRO_ACTION_VERBS):
        return False, "pro_too_abstract"

    if evidence_text:
        ok, reason = validate_pro_evidence_for_generation(evidence_text)
        if not ok:
            return False, reason

    ok, reason = validate_pro_concrete_details(text, evidence_text)
    if not ok:
        return False, reason

    return _validate_pro_age_hearing_output(text, evidence_text)


_PRO_AGE_WORDS = {
    **SIMPLE_NUMBER_WORDS,
    "одного": "1", "одной": "1", "двух": "2", "двум": "2", "трех": "3", "трем": "3",
    "четырех": "4", "четырем": "4", "пяти": "5", "шесть": "6", "шести": "6",
    "семь": "7", "семи": "7", "восемь": "8", "восьми": "8", "девять": "9", "девяти": "9",
    "десять": "10", "десяти": "10", "одиннадцать": "11", "одиннадцати": "11",
    "двенадцать": "12", "двенадцати": "12", "полтора": "1.5", "полутора": "1.5",
    "полторы": "1.5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12",
}
_PRO_AGE_NUMBER = rf"(?:\d{{1,3}}(?:[.,]\d{{1,2}})?|(?:{'|'.join(_PRO_AGE_WORDS)})\b)"
_PRO_AGE_UNIT = rf"(?:летн\w*|месячн\w*|{PARENT_AGE_UNIT_PATTERN})(?!\w)"
_PRO_AGE_ADJECTIVE_PREFIXES = {
    "одно": "1", "двух": "2", "трех": "3", "четырех": "4", "пяти": "5",
    "шести": "6", "семи": "7", "восьми": "8", "девяти": "9",
    "десяти": "10", "одиннадцати": "11", "двенадцати": "12", "тринадцати": "13",
    "четырнадцати": "14", "пятнадцати": "15", "шестнадцати": "16", "семнадцати": "17",
    "восемнадцати": "18", "девятнадцати": "19", "полу": "0.5", "полутора": "1.5",
}
for _tens_stem, _tens_value in (("двадцати", 20), ("тридцати", 30), ("сорока", 40),
                                 ("пятидесяти", 50), ("шестидесяти", 60), ("семидесяти", 70),
                                 ("восьмидесяти", 80), ("девяноста", 90)):
    _PRO_AGE_ADJECTIVE_PREFIXES[_tens_stem] = str(_tens_value)
    for _unit_stem in ("одно", "двух", "трех", "четырех", "пяти", "шести", "семи", "восьми", "девяти"):
        _PRO_AGE_ADJECTIVE_PREFIXES[_tens_stem + _unit_stem] = str(
            _tens_value + int(_PRO_AGE_ADJECTIVE_PREFIXES[_unit_stem])
        )
_PRO_AGE_ADJECTIVE_NUMBER = "|".join(sorted(_PRO_AGE_ADJECTIVE_PREFIXES, key=len, reverse=True))
_PRO_AGE_COMPOUND_NUMBER = rf"(?:\d{{1,3}}(?:[.,]\d{{1,2}})?|{_PRO_AGE_ADJECTIVE_NUMBER})"
_PRO_AGE_ADJECTIVE_RE = re.compile(
    rf"(?<!\w)(?:(?P<low>{_PRO_AGE_COMPOUND_NUMBER})\s*-\s*)?"
    rf"(?P<number>{_PRO_AGE_COMPOUND_NUMBER})-?"
    r"(?P<unit>летн\w*|лет(?:ок|к\w*)|месячн\w*|годовал\w*)\b"
)
_PRO_AGE_DURATION_NOUN_RE = re.compile(r"\s+(?:опыт|стаж|практик)\w*\b")


def _normalize_pro_age_adjectives(text: str) -> str:
    def replace_age(match: re.Match) -> str:
        # A duration adjective modifies experience/tenure, not a child's age.
        if _PRO_AGE_DURATION_NOUN_RE.match(text, match.end()):
            return " " * len(match[0])
        unit = "месяцев" if match["unit"].startswith("месячн") else "лет"
        def number(token: str) -> str:
            return _PRO_AGE_ADJECTIVE_PREFIXES.get(token, token)
        low = number(match["low"]) + "-" if match["low"] else ""
        return low + number(match["number"]) + " " + unit

    text = _PRO_AGE_ADJECTIVE_RE.sub(replace_age, text)
    return re.sub(r"\bгодовал\w*\b", "1 год", text)


_PRO_LIFE_YEAR_ORDINALS = (
    (1, r"перв\w*|first"), (2, r"втор\w*|second"),
    (3, r"трет\w*|third"), (4, r"четверт\w*|fourth"),
    (5, r"пят\w*|fifth"), (6, r"шест\w*|sixth"),
    (7, r"седьм\w*|seventh"), (8, r"восьм\w*|eighth"),
    (9, r"девят\w*|ninth"), (10, r"десят\w*|tenth"),
    (11, r"одиннадцат\w*|eleventh"), (12, r"двенадцат\w*|twelfth"),
    (13, r"тринадцат\w*|thirteenth"), (14, r"четырнадцат\w*|fourteenth"),
    (15, r"пятнадцат\w*|fifteenth"), (16, r"шестнадцат\w*|sixteenth"),
    (17, r"семнадцат\w*|seventeenth"), (18, r"восемнадцат\w*|eighteenth"),
    (19, r"девятнадцат\w*|nineteenth"), (20, r"двадцат\w*|twentieth"),
)
_PRO_LIFE_YEAR_RE = re.compile(
    r"\b(?:(?P<digit>\d{1,3})(?:-?(?:й|го|му|м|ый|ой|st|nd|rd|th))|"
    + "|".join(f"(?P<year_{n}>{pattern})" for n, pattern in _PRO_LIFE_YEAR_ORDINALS)
    + r")\s+(?:год(?:а|у|е|ом)?\s+жизни|year\s+of\s+life)\b"
)



_PRO_CLOSED_AGE_RE = re.compile(
    rf"(?<![\w.,])(?:(?P<between>between)\s+|(?:от|from)\s+)?"
    rf"(?P<low>{_PRO_AGE_NUMBER})(?:[ \t-]*(?P<low_unit>{_PRO_AGE_UNIT}))?"
    rf"\s*(?(between)\band\b|(?:-|\b(?:до|to|through)\b))\s*"
    rf"(?P<high>{_PRO_AGE_NUMBER})[ \t-]*(?P<unit>{_PRO_AGE_UNIT})"
)
_PRO_AGE_LIMIT_RE = re.compile(
    rf"(?<![\w.,])(?:(?P<start>начиная\s+с|starting\s+at|не\s+младше|с|от|from|at\s+least)"
    rf"|(?P<after>старше|после|older\s+than|over|after)"
    rf"|(?P<until>до|младше|under|younger\s+than|before)"
    rf"|(?P<through>не\s+старше|up\s+to|at\s+most))?\s*"
    rf"(?P<number>{_PRO_AGE_NUMBER})\s*(?P<plus>\+)?[ \t-]*(?P<unit>{_PRO_AGE_UNIT})"
    rf"(?:[ -]+old\b)?(?:\s*(?P<suffix>\+|(?:и|или|and|or)\s+"
    r"(?:старше|младше|older|younger|more|less)\b|включительно\b|inclusive\b))?"
)
_PRO_AGE_CATEGORIES = {
    "newborn": r"новорожден\w*|newborns?|neonates?",
    # Education stages are not interchangeable with numeric age ranges.
    "nursery": r"ясельн\w*\s+возраст\w*|ясельник\w*|nursery[- ]aged?",
    "kindergarten": r"детсадов(?:ец|ц\w*)|kindergarteners?|kindergartners?",
    "first_grade": r"первоклассник\w*|(?:перв\w*|1-?(?:го|м|й|ом)?)\s+класс\w*|first[- ]grad(?:e|ers?)",
    "second_grade": r"второклассник\w*|(?:втор\w*|2-?(?:го|м|й|ом)?)\s+класс\w*|second[- ]grad(?:e|ers?)",
    # Russian kindergarten groups name age bands; no English term maps to them exactly.
    "kindergarten_prep_group": r"подготовительн\w*\s+групп\w*",
    "kindergarten_senior_group": r"старш\w*\s+групп\w*",
    "one_year_group": r"годовасик\w*",
    "infant": r"младен\w*|груднич\w*|грудн\w*\s+(?:возраст\w*|дет\w*|ребен\w*)|infants?|bab(?:y|ies)(?![- ]talk\b)",
    "toddler": r"тоддлер\w*|(?:дет\w*|ребен\w*)\s+раннего\s+возраста|toddlers?",
    "young_preschool": r"младш\w*\s+(?:дошкольник\w*|дошкольн\w*\s+возраст\w*)|younger\s+preschoolers?",
    "older_preschool": r"старш\w*\s+(?:дошкольник\w*|дошкольн\w*\s+возраст\w*)|older\s+preschoolers?",
    "preschool": r"дошкольник\w*|дошкольн\w*\s+возраст\w*|preschool(?:ers?|[- ]aged?)?",
    "early_school": r"младш\w*\s+(?:школьник\w*|школьн\w*\s+возраст\w*)|"
        r"early\s+(?:primary|elementary)[- ]school(?:[- ]aged?)?",
    "school": r"школьник\w*|школьн\w*\s+возраст\w*|school[- ]aged?",
    "teen": r"подрост\w*|teens?|teenagers?|adolescents?",
}
_PRO_AGE_CATEGORY_RE = re.compile(
    r"\b(?:" + "|".join(f"(?P<{key}>{pattern})" for key, pattern in _PRO_AGE_CATEGORIES.items()) + r")\b"
)
_PRO_AGE_FROM_BIRTH_RE = re.compile(
    r"\b(?:с\s+рождения|от\s+рождения|(?:from|since)\s+birth|"
    r"from\s+the\s+time\s+(?:they\s+are|(?:he|she)\s+is)\s+born)\b"
)


def _pro_age_claims(text: str) -> set[tuple]:
    """Keep exact age bounds and explicit age groups distinct."""
    value = re.sub(r"[‐‑‒–—−]", "-", _normalize_scan_text(text))
    value = _normalize_pro_age_adjectives(value)
    value = _mask_professional_duration_years(value)
    value = re.sub(r"\b(?:с|от)\s+рождения\s+(?:и\s+)?до\b", "от 0 до", value)
    value = re.sub(r"\bfrom\s+birth\s+(?:to|through)\b", "from 0 to", value)
    value = re.sub(r"(?<=\d)-?(?:х|ти)\b(?=\s+(?:лет|год|месяц|мес\b))", "", value)

    def half_year(match: re.Match) -> str:
        number = match[1] if match[1].isdigit() else _PRO_AGE_WORDS.get(match[1], "")
        return f"{number},5 {match[2]}" if number.isdigit() else match[0]

    value = re.sub(
        r"\b(\d{1,2}|[a-zа-я]+)\s+(?:с\s+половиной|and\s+a\s+half)\s+(лет|года?|years?)\b", half_year, value
    )
    value = re.sub(r"\b(до|от|с|младше|старше|после)\s+года\b", r"\1 1 год", value)
    claims = {("category", match.lastgroup) for match in _PRO_AGE_CATEGORY_RE.finditer(value)}

    def record_life_year(match: re.Match) -> str:
        year = int(match["digit"]) if match["digit"] else next(
            n for n, _ in _PRO_LIFE_YEAR_ORDINALS if match[f"year_{n}"]
        )
        # The second year of life is [12, 24) months, not "2 years old".
        claims.add(("life_year", year))
        return " " * len(match[0])

    value = _PRO_LIFE_YEAR_RE.sub(record_life_year, value)
    if _PRO_AGE_FROM_BIRTH_RE.search(value):
        claims.add(("start", 0))

    def months(number: str, unit: str) -> Decimal:
        return Decimal(_PRO_AGE_WORDS.get(number, number).replace(",", ".")) * _age_value_to_months(1, unit)

    def record_closed(match: re.Match) -> str:
        unit = match["unit"]
        low = months(match["low"], match["low_unit"] or unit)
        high = months(match["high"], unit)
        # Retain the established exact range policy and normalize equivalent units.
        claims.add(("closed", min(low, high), max(low, high)))
        return " " * len(match[0])

    value = re.sub(
        r"\b(\d{1,3})\s+(?:год(?:а)?|лет|years?)\s+(?:(?:и|and)\s+)?"
        r"(\d{1,2})\s+(?:месяц(?:а|ев)?|months?)\b",
        lambda match: f"{int(match[1]) * 12 + int(match[2])} месяцев",
        value,
    )
    remaining = _PRO_CLOSED_AGE_RE.sub(record_closed, value)
    for match in _PRO_AGE_LIMIT_RE.finditer(remaining):
        age = months(match["number"], match["unit"])
        suffix = match["suffix"] or ""
        kind = next((name for name in ("start", "after", "until", "through") if match[name]), "")
        inclusive_end = suffix in {"включительно", "inclusive"}
        if kind == "until" and inclusive_end:
            kind = "through"
        if not kind:
            if match["plus"] or suffix == "+" or suffix.endswith(("старше", "older", "more")):
                kind = "start"
            elif suffix and not inclusive_end:
                kind = "through"
        claims.add((kind, age) if kind else ("closed", age, age))
    return claims


_PRO_HEARING_REACTION_RE = re.compile(
    r"\b(?:повтор\w*|произнос\w*|произнес\w*|ответ\w*|отвеч\w*|(?:с)?реагир\w*|реакци\w*|"
    r"отклик\w*|поворачива\w*|поворот\w*|поверну\w*|различ\w*|выполня\w*|выполнил\w*|"
    r"отозва\w*|замет\w*|имитир\w*|жестикулир\w*|кива\w*|(?:у)?слыш\w*)\b"
)
_PRO_HEARING_LOSS = (r"(?:(?:нарушен\w*|снижен\w*|потер\w*)\s+слух\w*|"
                     r"слухов\w*\s+нарушен\w*|проблем\w*\s+со\s+слух\w*|тугоухост\w*|глухот\w*)")
_PRO_HEARING_CHECK = r"(?:провер\w*|обследова\w*|тестирова\w*)"
_PRO_HEARING_NO_NEED = r"(?:можно\s+не|не\s+(?:нужно|надо|обязательно|требуется|стоит)|нет\s+необходимости)"
_PRO_HEARING_SUBJECT = r"(?:у\s+(?:него|нее|них|ребен\w*|дет\w*|малыш\w*)\s+)?"
# A finite exclusion verb is itself a diagnostic conclusion, not merely a
# referral to have the condition investigated (e.g. "исключить у сурдолога").
_PRO_HEARING_EXCLUSION_RE = re.compile(r"^исключ(?:ает|ают|ал[аи]?|ил[аи]?|ит|ат)\b")
_PRO_HEARING_EXCLUSION_INFINITIVE_RE = re.compile(r"^исключить\b")
_PRO_HEARING_EXCLUSION_BASIS_RE = re.compile(r"\b(?:можно|позволя\w*)\s*$")
_PRO_HEARING_SPECIALIST = r"(?:сурдолог\w*|аудиолог\w*|лор(?:у|а|ом|е)?)"
_PRO_HEARING_CARE = (
    rf"(?:(?:консультаци\w*|прием\w*|визит\w*|посещени\w*)\s+(?:(?:к|у)\s+)?{_PRO_HEARING_SPECIALIST}|"
    rf"(?:к|у)\s+{_PRO_HEARING_SPECIALIST}(?:\s+(?:идти|ходить|обращаться|записываться|записаться))?|"
    rf"{_PRO_HEARING_SPECIALIST}|аудиометри\w*|аудиограмм\w*|(?:аудиологическ\w*|сурдологическ\w*)\s+(?:обследован\w*|провер\w*|скрининг\w*)|"
    rf"(?:проверк\w*|проверять|проверить|обследован\w*|исследован\w*|скрининг\w*)\s+слух\w*(?:\s+у\s+(?:{_PRO_HEARING_SPECIALIST}|специалист\w*))?)"
)
_PRO_HEARING_CARE_ACTION = r"(?:идти|ходить|обращаться|записываться|записаться|проходить|пройти|делать|сделать|проводить|провести)"
_PRO_HEARING_CARE_DELAY = r"(?:отложить|откладывать|перенести|отсрочить|отсрочивать|отменить|отменять)"
_PRO_HEARING_CARE_REFUSAL = (
    rf"(?:{_PRO_HEARING_NO_NEED}|не\s+(?:нуж(?:ен|н\w*)|обязател\w*|требу\w*|целесообразн\w*)|излишн\w*|незачем)"
)
_PRO_HEARING_CARE_AVOIDANCE = (
    rf"(?:(?:{_PRO_HEARING_CARE_ACTION}\s+)?{_PRO_HEARING_CARE}\s+(?:(?:{_PRO_HEARING_CARE_ACTION}\s+)?{_PRO_HEARING_CARE_REFUSAL}(?:\s+{_PRO_HEARING_CARE_ACTION})?|"
    rf"можно\s+{_PRO_HEARING_CARE_DELAY})|"
    rf"{_PRO_HEARING_CARE_REFUSAL}\s+(?:{_PRO_HEARING_CARE_ACTION}\s+)?{_PRO_HEARING_CARE}|"
    rf"можно\s+{_PRO_HEARING_CARE_DELAY}\s+{_PRO_HEARING_CARE})"
)
_PRO_HEARING_STATUS_RE = re.compile(
    rf"\b(?:{_PRO_HEARING_CARE_AVOIDANCE}|"
    rf"слух\w*\s+(?:{_PRO_HEARING_SUBJECT}|ребенка\s+)(?:в\s+(?:норме|порядке)|нормальн\w*|сохранен\w*|хорош\w*|не\s+нарушен\w*)|"
    rf"со\s+слух\w*\s+{_PRO_HEARING_SUBJECT}(?:проблем\w*|нарушен\w*)\s+нет|"
    r"слухов\w*\s+функци\w*\s+сохран\w*|"
    rf"слухов\w*\s+восприяти\w*\s+{_PRO_HEARING_SUBJECT}в\s+норме|"
    r"в\s+норме\s+(?:(?:его|ее)\s+)?слух\w*|"
    r"(?:нормальн\w*|сохранн\w*|хорош\w*)\s+слух\w*|"
    r"(?:хорошо|нормально)\s+слыш\w*|слыш\w*\s+(?:хорошо|нормально)|"
    rf"{_PRO_HEARING_LOSS}\s+{_PRO_HEARING_SUBJECT}(?:нет|исключен\w*|отсутств\w*)|"
    rf"{_PRO_HEARING_SUBJECT}(?:нет|отсутств\w*|исключ\w*)\s+{_PRO_HEARING_LOSS}|"
    rf"со\s+слух\w*\s+{_PRO_HEARING_SUBJECT}(?:все\s+)?(?:в\s+порядке|хорошо)|"
    # Checking is not necessary: a negative action is a positive reassurance.
    rf"слух\w*\s+{_PRO_HEARING_NO_NEED}\s+{_PRO_HEARING_CHECK}|"
    rf"{_PRO_HEARING_NO_NEED}\s+{_PRO_HEARING_CHECK}\s+слух\w*|"
    rf"(?:слух\w*\s+{_PRO_HEARING_CHECK}|{_PRO_HEARING_CHECK}\s+слух\w*)\s+"
    r"не\s+(?:нужно|надо|обязательно|требуется|стоит)|"
    r"(?:проверка|обследование)\s+слух\w*\s+не\s+(?:нужн\w*|требуется|обязательн\w*)|"
    r"(?P<bare_perception>(?:он|она|они|ребенок|малыш)\s+слыш(?:ит|ат))(?=\s*(?:$|[,–—:]))|"
    r"(?:провер\w*|оцен\w*|определ\w*)\s+(?:состояние\s+)?слух\w*)\b"
)
_PRO_HEARING_CONCLUSION_RE = re.compile(
    r"\b(?:значит|следовательно|поэтому|так\s+что|означа\w*|доказыва\w*|подтвержда\w*|"
    r"свидетельству\w*|показыва\w*|говорит\s+о|указывает\s+на|делать\s+вывод|"
    r"признак\w*|показател\w*|доказательств\w*|"
    r"можно\s+(?:сделать\s+вывод|заключить|считать|определить|проверить|исключить))\b"
)
_PRO_HEARING_NEGATED_BEFORE_RE = re.compile(
    r"\b(?:не\s+(?:значит|явля\w*|означа\w*|доказыва\w*|подтвержда\w*|свидетельству\w*|"
    r"говорит\s+о|указывает\s+на|позволя\w*|да[ею]т\s+оснований|показыва\w*|исключа\w*|можно|следует|стоит|"
    r"признак\w*|показател\w*|доказательств\w*)"
    r"|нельзя|невозможно|нет\s+оснований)(?:\s*,?\s+[\w-]+){0,8}\s*,?\s*$"
)
_PRO_HEARING_NEGATED_AFTER_RE = re.compile(
    r"^\s*(?:(?:судить|говорить|заключать|утверждать)\s+)?(?:нельзя|невозможно|"
    r"не\s+(?:подтвержда\w*|следует|доказыва\w*))\b"
)
_PRO_HEARING_STATUS_BASIS_RE = re.compile(
    r"^\s*[,–—]?\s*(?:если|поскольку|потому\s+что|так\s+как|ведь|судя\s+по|по\s+реакции)\b"
)
_PRO_HEARING_REFERRAL_AFTER_RE = re.compile(r"^\s+у\s+(?:аудиолог|сурдолог|врач|специалист)\w*\b")
_PRO_HEARING_REFERRAL_RE = re.compile(
    r"\b(?:обрат\w*|направ\w*|обсуд\w*)\b[^,.!?;]{0,65}"
    r"\b(?:аудиолог\w*|сурдолог\w*|врач\w*|специалист\w*)\b[^,.!?;]{0,35}"
    r"(?:,?\s*(?:чтобы|для)\s+)?$"
)


def _pro_infers_hearing_status(text: str) -> bool:
    previous_reaction = False
    clauses = re.split(r"[.!?;\n]+|,\s*(?:но|а|однако)\s+|\s+однако\s+", text)
    for clause in clauses:
        if not clause.strip():
            continue
        reaction = bool(_PRO_HEARING_REACTION_RE.search(clause))
        parent_ok, _ = _validate_parent_hearing_inference_output(clause)
        end_of_last_status = 0
        for match in _PRO_HEARING_STATUS_RE.finditer(clause):
            before = clause[end_of_last_status:match.start()]
            after = clause[match.end():]
            end_of_last_status = match.end()
            if (_PRO_HEARING_NEGATED_BEFORE_RE.search(before)
                    or PARENT_HEARING_NEGATED_INFERENCE_RE.search(before)
                    or _PRO_HEARING_NEGATED_AFTER_RE.match(after)
                    or _PRO_HEARING_REFERRAL_RE.search(before)
                    or _PRO_HEARING_REFERRAL_AFTER_RE.match(after)):
                continue
            # Ignore an embedded question rather than treating it as a result.
            if re.match(r"\s+ли\b", after):
                continue
            if reaction or previous_reaction:
                explicit_conclusion = _PRO_HEARING_CONCLUSION_RE.search(before) or (
                    reaction and (_PRO_HEARING_CONCLUSION_RE.match(after.strip())
                                  or _PRO_HEARING_STATUS_BASIS_RE.match(after))
                )
                # Both directions of a causal assertion: response -> status,
                # and status -> purported behavioral proof. A bare perception
                # verb needs an explicit inference link, not mere proximity.
                direct_link = _PRO_HEARING_REACTION_RE.search(before) and (
                    re.search(r"[,–—:-]\s*$", before)
                    or re.search(r"\bпо\s+(?:ответ|реакци|поворот|отклик|произнош|повтор)\w*", before)
                )
                reverse_link = (re.match(r"\s*[-–—:]\s*", after)
                                and _PRO_HEARING_REACTION_RE.search(after))
                if match["bare_perception"] and not (
                    (previous_reaction or _PRO_HEARING_REACTION_RE.search(before + " " + after))
                    and (explicit_conclusion or direct_link or reverse_link)
                ):
                    continue
                # A standalone finite verb may refer back to the immediately
                # preceding reaction; do not treat an unrelated subject as it.
                refers_to_reaction = reaction or (
                    previous_reaction and re.fullmatch(r"\s*(?:это|такое поведение)?\s*", before)
                )
                exclusion_conclusion = refers_to_reaction and (
                    _PRO_HEARING_EXCLUSION_RE.match(match[0]) or (
                        _PRO_HEARING_EXCLUSION_INFINITIVE_RE.match(match[0])
                        and _PRO_HEARING_EXCLUSION_BASIS_RE.search(before)
                    )
                )
                if explicit_conclusion or direct_link or reverse_link or exclusion_conclusion or not parent_ok or (
                    previous_reaction and not before.strip()
                ):
                    return True
        previous_reaction = reaction
    return False


def _validate_pro_age_hearing_output(text: str, evidence_text: str) -> Tuple[bool, str]:
    lines = [
        line for line in _normalize_scan_lines(text)
        if not re.match(r"^(?:(?:источник|source)\s*[:：]|🔗|#)", line)
    ]
    content = "\n".join(lines)
    if not _pro_age_claims(content).issubset(_pro_age_claims(evidence_text)):
        return False, "pro_age_not_grounded"
    if _pro_infers_hearing_status(content):
        return False, "pro_false_hearing_inference"
    return True, "ok"


def _extract_section_after_header(text: str, header_pattern: str, stop_patterns: List[str]) -> str:
    lines = (text or "").splitlines()
    collecting = False
    collected: List[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if collecting:
                continue
            continue

        if re.match(header_pattern, stripped, flags=re.IGNORECASE):
            collecting = True
            after = re.sub(header_pattern, "", stripped, flags=re.IGNORECASE).strip()
            if after:
                collected.append(after)
            continue

        if collecting:
            if any(re.match(p, stripped, flags=re.IGNORECASE) for p in stop_patterns):
                break
            collected.append(stripped)

    return " ".join(collected).strip()


PARENT_BENEFIT_HEADER_RE = r"^💡\s*Что это да[её]т\s*[:：]?\s*"
PARENT_OBSERVABLE_BENEFIT_RE = re.compile(
    r"\b(?:повторя\w*|произнос\w*|называ\w*|выбира\w*|показыва\w*|различа\w*|отвеча\w*|"
    r"составля\w*|пересказыва\w*|выполня\w*|указыва\w*|сортиру\w*|соединя\w*|наход\w*|"
    r"замеча\w*|наблюд\w*|появля\w*|поддержива\w*|участв\w*|обраща\w*|слыш\w*|говор\w*|смотр\w*|"
    r"реагир\w*|жест\w*|лепет\w*|принос\w*)\b",
    re.IGNORECASE,
)
PARENT_NONOBSERVABLE_BENEFIT_RE = re.compile(
    r"(?:развива\w*\s+(?:словар\w*|понимани\w*|речев\w*\s+развити\w*)|формир\w*\s+навык|"
    r"стимулир\w*\s+речев\w*\s+развити\w*|активир\w*\s+речев\w*\s+центр|"
    r"формир\w*\s+нейронн\w*\s+связ\w*|связыва\w*\s+(?:звук\w*\s+с\s+образ\w*|слово\w*\s+с\s+предмет\w*)|"
    r"исправля\w*\s+(?:произношени\w*|нарушени\w*)|закрепля\w*\s+правильн\w*\s+произношени\w*|"
    r"нормализ\w*\s+реч\w*|укрепля\w*\s+артикуляционн\w*\s+аппарат|"
    r"(?:улучш\w*|удержива\w*)\s+внимани\w*)",
    re.IGNORECASE,
)


def _extract_parent_benefit_section(text: str) -> str:
    return _extract_section_after_header(
        text,
        PARENT_BENEFIT_HEADER_RE,
        [
            r"^Источник\s*:", r"^🔗", r"^#", r"^💬", r"^📊", r"^👶", r"^❓", r"^🧩", r"^🏠",
            r"^🎲", r"^🌍", r"^🔴", r"^🧭", r"^Ориентиры\s*:",
        ],
    )


def _validate_parent_observable_benefit_output(text: str, thematic: bool = False) -> Tuple[bool, str]:
    benefit = _extract_parent_benefit_section(text)
    if not benefit:
        if re.search(PARENT_BENEFIT_HEADER_RE, text or "", flags=re.IGNORECASE | re.MULTILINE):
            return False, "thematic_nonobservable_benefit" if thematic else "parent_nonobservable_benefit"
        return True, "ok"
    normalized = _normalize_scan_text(benefit)
    if PARENT_NONOBSERVABLE_BENEFIT_RE.search(normalized):
        return False, "thematic_nonobservable_benefit" if thematic else "parent_nonobservable_benefit"
    if not PARENT_OBSERVABLE_BENEFIT_RE.search(normalized):
        return False, "thematic_nonobservable_benefit" if thematic else "parent_nonobservable_benefit"
    return True, "ok"


PARENT_DIAGNOSTIC_TARGET_RE = re.compile(
    r"(?:\bзадерж\w*\s+(?:реч\w*|речев\w*\s+развити\w*)\b|"
    r"\b(?:речев\w*|языков\w*)\s+расстройств\w*\b|"
    r"\bрасстройств\w*\s+(?:реч\w*|язык\w*|развити\w*)\b|"
    r"\b(?:алали\w*|аутиз\w*|рас\b|диагноз\w*)\b|"
    r"\b(?:speech|language|developmental)\s+delay\b|"
    r"\b(?:speech|language|developmental)\s+disorder\b|"
    r"\b(?:autism|autism\s+spectrum\s+disorder|asd|diagnos(?:is|es))\b)",
    re.IGNORECASE,
)
PARENT_DIAGNOSTIC_PREEXISTING_RE = re.compile(
    r"(?:\bесли\s+у\s+(?:реб[её]нка|малыш\w*)\s+уже\s+диагностир\w*|"
    r"\b(?:для\s+)?дет\w*\s+с\s+(?:уже\s+)?диагностир\w*|"
    r"\bfor\s+children\s+with\s+(?:an?\s+)?diagnosed\b|"
    r"\bif\s+(?:a|the|your)\s+child\s+(?:already\s+)?has\s+(?:a\s+)?diagnosed\b)",
    re.IGNORECASE,
)
PARENT_DIAGNOSTIC_NEGATED_RE = re.compile(
    r"(?:\bне\s+означа\w*\b|\bне\s+явля\w*\s+диагноз\w*\b|"
    r"\bнельзя\s+(?:по\s+\w+\s+){0,3}(?:диагностир\w*|подтверд\w*|исключ\w*)\b|"
    r"\bне\s+(?:диагностир\w*|подтвержда\w*|подтверд\w*|исключа\w*)\b|"
    r"\bне\s+позволя\w*.{0,45}\b(?:диагностир\w*|подтверд\w*|исключ\w*)\b|"
    r"\bdoes\s+not\s+mean\b|\bdoesn't\s+mean\b|"
    r"\b(?:does\s+not|doesn't|cannot|can't)\s+(?:diagnos\w*|confirm\w*|detect\w*)\b|"
    r"\b(?:does\s+not|doesn't|cannot|can't)\s+rule\s+out\b|"
    r"\bis\s+not\s+(?:a\s+)?diagnos\w*\b|"
    r"\bcannot\s+be\s+(?:diagnosed|established|confirmed)\b)",
    re.IGNORECASE,
)
PARENT_DIAGNOSTIC_CHILD_ASSIGNMENT_RE = re.compile(
    r"(?:\bу\s+(?:(?:вашего|этого)\s+)?(?:реб[её]нка|малыш\w*)\b|\bу\s+(?:него|не[её])\b)"
    r".{0,35}" + PARENT_DIAGNOSTIC_TARGET_RE.pattern + r"|"
    r"\b(?:(?:этот|ваш)\s+)?(?:реб[её]нок|малыш\w*)\b.{0,25}\b(?:име\w*|страда\w*)\b.{0,25}"
    + PARENT_DIAGNOSTIC_TARGET_RE.pattern + r"|"
    r"\b(?:your|the|this)\s+(?:child|toddler)\b.{0,25}\bhas\b.{0,25}"
    + PARENT_DIAGNOSTIC_TARGET_RE.pattern,
    re.IGNORECASE,
)
PARENT_DIAGNOSTIC_INFERENCE_RE = re.compile(
    r"(?:\bесли\b|\bкогда\b|\bif\b|\bwhen\b).{0,140}"
    r"(?:\bзначит\b|\bознача\w*\b|\bэто\s+признак\b|\bпоэтому\b|\bthat\s+means\b|\btherefore\b)"
    r".{0,100}" + PARENT_DIAGNOSTIC_TARGET_RE.pattern + r"|"
    r"(?:\bпоэтому\b|\bзначит\b|\bэто\s+означа\w*\b|\bэто\s+признак\b|\bthat\s+means\b|\btherefore\b)"
    r".{0,100}" + PARENT_DIAGNOSTIC_TARGET_RE.pattern,
    re.IGNORECASE,
)
PARENT_DIAGNOSTIC_HOME_TOOL_RE = re.compile(
    r"(?:\bпо\s+(?:этой|этому)?\s*(?:игр\w*|упражнен\w*|тест\w*|задани\w*)\b|"
    r"\b(?:домашн\w*\s+)?(?:игр\w*|упражнен\w*|тест\w*|задани\w*)\b)"
    r".{0,90}\b(?:выявля\w*|подтвержда\w*|подтверд\w*|диагностир\w*|исключа\w*|определя\w*)\b"
    r".{0,90}" + PARENT_DIAGNOSTIC_TARGET_RE.pattern + r"|"
    r"\b(?:this|the|a)\s+(?:home\s+)?(?:game|exercise|task|test)\b.{0,90}"
    r"\b(?:detect\w*|confirm\w*|diagnos\w*|rule\s+out)\b.{0,90}"
    + PARENT_DIAGNOSTIC_TARGET_RE.pattern,
    re.IGNORECASE,
)


def _parent_diagnostic_segments(text: str) -> List[str]:
    segments: List[str] = []
    for raw_line in (text or "").replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"^🔴\s*Миф\s*[:：]", line, flags=re.IGNORECASE):
            continue
        lowered = line.lower()
        if line.startswith("#") or lowered.startswith("источник:") or line.startswith("🔗"):
            continue
        segments.extend(
            part.strip()
            for part in re.split(r"(?<=[.!?;])\s+", line)
            if part.strip()
        )
    return segments


def _parent_diagnostic_role_violation(segment: str) -> bool:
    if not PARENT_DIAGNOSTIC_TARGET_RE.search(segment):
        return False
    if PARENT_DIAGNOSTIC_PREEXISTING_RE.search(segment):
        return False
    if PARENT_DIAGNOSTIC_NEGATED_RE.search(segment):
        return False
    return bool(
        PARENT_DIAGNOSTIC_CHILD_ASSIGNMENT_RE.search(segment)
        or PARENT_DIAGNOSTIC_INFERENCE_RE.search(segment)
        or PARENT_DIAGNOSTIC_HOME_TOOL_RE.search(segment)
    )


# Hearing status is not a diagnosis a parent can derive from a game or a
# behavioral response. Keep this check parent-only: the professional validator
# has a separate contract and the generic diagnostic-role exemptions are broad.
_PARENT_HEARING_BEHAVIOR_RE = re.compile(
    _PRO_HEARING_REACTION_RE.pattern + r"|\b(?:игр\w*|упражнен\w*|задани\w*|"
    r"молч\w*|слуша\w*|показал\w*|показыва\w*|указыва\w*|хлоп\w*|вздрагива\w*)\b"
)
_PARENT_HEARING_RESULT_RE = re.compile(
    rf"\b(?:(?P<loss>(?:страда(?:ет|ют)\s+)?"
    rf"(?:(?:двусторонн\w*|односторонн\w*|выраженн\w*)\s+){{0,2}}{_PRO_HEARING_LOSS})|"
    rf"{_PRO_HEARING_CARE_AVOIDANCE}|"
    r"слух\s+(?:(?:у\s+(?:него|нее|ребенка|малыша)|ребенка)\s+)?"
    r"(?:в\s+(?:норме|порядке)|нормальн\w*|хорош\w*|плох\w*|(?:полностью\s+)?сохранен\w*|нарушен\w*|снижен\w*|не\s+нарушен\w*)|"
    r"со\s+слухом\s+(?:у\s+(?:него|нее|ребенка|малыша)\s+)?"
    r"(?:все\s+)?(?:в\s+порядке|хорошо|(?:проблем|нарушений)\s+нет)|"
    r"слухов\w*\s+(?:функци\w*\s+сохран\w*|восприяти\w*\s+в\s+норме)|"
    r"(?:нормальн\w*|хорош\w*|плох\w*|сохранн\w*)\s+слух\w*|"
    r"(?:хорошо|нормально|плохо)\s+слыш\w*|слыш\w*\s+(?:хорошо|нормально|плохо)|"
    r"глух(?:а|и|ой|ая|ие)?|(?:не\s+)?слыш(?:ит|ат)(?=\s*(?:$|[,.!?;:–—])))\b"
)
_PARENT_HEARING_LINK_RE = re.compile(
    _PRO_HEARING_CONCLUSION_RE.pattern + r"|\b(?:подтверд\w*|исключа\w*|"
    r"можно\s+(?:судить|установить)|сдела\w*\s+вывод|выявля\w*|диагностир\w*|"
    r"таким\s+образом|стало\s+быть|вывод(?=\s*:))\b"
)
# Only an assertion immediately attached to this result is relevant. In
# particular, "стоит обратиться ... чтобы исключить" is not a diagnosis.
_PARENT_HEARING_RESULT_PREFIX_RE = re.compile(
    r"\s*(?:(?:это|у\s+(?:него|нее|них|ребенка|малыша|детей)|он|она|ребенок|малыш|"
    r"есть|имеется|нет|не\s+может\s+быть|не|точно|явно|однозначно|действительно|определенно|"
    r"уже|выявлено|наблюдается|исключено|подтверждено|о\s+наличии|об\s+отсутствии)\s+){0,8}"
)
_PARENT_HEARING_NONASSERTIVE_LINK_RE = re.compile(
    r"\b(?:не\s+(?:(?:явля\w*|служ\w*)\s+)?|(?:нельзя|невозможно)\s*|(?:может|могут)\s+(?:быть\s+)?)$"
)


def _parent_hearing_diagnostic_inference(segment: str, previous_behavior: bool) -> bool:
    normalized = segment.lower().replace("ё", "е")
    normalized = re.sub(r"^\s*(?:но|однако|зато)\s+", "", normalized)
    for clause in re.split(r",?\s+\b(?:но|однако|зато)\s+|,\s+а\s+", normalized):
        behavior = bool(_PARENT_HEARING_BEHAVIOR_RE.search(clause))
        for result in _PARENT_HEARING_RESULT_RE.finditer(clause):
            before, after = clause[:result.start()], clause[result.end():]
            # A bare condition name may introduce general information, not an
            # assertion about the child (e.g. "снижение слуха может влиять ...").
            if result["loss"] and not re.match(
                r"^\s*(?:$|[,.!?;:–—]|(?:(?:точно|явно|однозначно)\s+)?(?:есть|нет|исключен\w*|отсутств\w*|"
                r"подтвержден\w*|не\s+может\s+быть|у\s+(?:него|нее|ребенка|малыша)|поскольку|потому\s+что|"
                r"так\s+как|ведь|если)\b)", after
            ):
                continue
            link = None
            for match in reversed(list(_PARENT_HEARING_LINK_RE.finditer(before))):
                tail = before[match.end():].lstrip(" \t,:–—")
                tail = re.sub(r"^(?:том,?\s+)?что\b\s*", "", tail, count=1)
                if _PARENT_HEARING_RESULT_PREFIX_RE.fullmatch(tail):
                    link = match
                    break
            if link is not None:
                basis = before[:link.start()]
                # A denial, uncertainty or prior clinical attribution applies
                # to this link, never to the entire sentence.
                if (_PARENT_HEARING_NONASSERTIVE_LINK_RE.search(basis)
                        or re.search(r",\s*(?:аудиолог|сурдолог|врач)\w*\s+(?:ранее|уже)\s*$", basis)):
                    continue
                if _PARENT_HEARING_BEHAVIOR_RE.search(basis) or (
                    previous_behavior and re.fullmatch(
                        r"\s*(?:и\s+)?(?:это\s+)?(?:(?:точно|явно|однозначно)\s+)?", basis
                    )
                ):
                    return True
                continue
            # A result attributed to an actual clinical assessment is not a
            # behavioral inference merely because an observation precedes it.
            if re.match(
                r"^(?:\s+по\s+(?:заключению|результатам\s+обследования\s+у)\s+"
                r"(?:аудиолога|сурдолога|врача)\b|"
                r"(?:\s+по\s+(?:данным|результатам)\s+аудиометрии\b|"
                r",\s*(?:диагностированн\w*|подтвержденн\w*)\s+(?:аудиологом|сурдологом|врачом)\b)"
                r"\s*[.!?;]?\s*$)",
                after,
            ):
                continue
            # Direct juxtaposition: "не отвечает — у него нарушение слуха".
            for separator in re.finditer(r"[,:–—]", before):
                if (_PARENT_HEARING_BEHAVIOR_RE.search(before[:separator.start()])
                        and _PARENT_HEARING_RESULT_PREFIX_RE.fullmatch(before[separator.end():])):
                    return True
            if _PARENT_HEARING_RESULT_PREFIX_RE.fullmatch(before):
                if previous_behavior and re.match(r"^\s*(?:$|[.!?;])", after):
                    return True
                if (re.match(r"^\s*(?:[,–—:]\s*)?(?:потому\s+что|поскольку|так\s+как|ведь|если)\b", after)
                        and _PARENT_HEARING_BEHAVIOR_RE.search(after)):
                    return True
            if re.fullmatch(r"\s*по\s+(?:реакци|ответ|отклик|произнош|повтор)\w*\s+", before):
                return True
        previous_behavior = behavior or (
            previous_behavior and bool(re.match(r"\s*(?:и\s+)?это\b", clause))
        )
    return False


def _validate_parent_diagnostic_role_output(text: str) -> Tuple[bool, str]:
    previous_behavior = False
    for segment in _parent_diagnostic_segments(text):
        if _parent_hearing_diagnostic_inference(segment, previous_behavior):
            return False, "parent_false_hearing_inference"
        if _parent_diagnostic_role_violation(segment):
            return False, "parent_diagnostic_role_violation"
        previous_behavior = bool(_PARENT_HEARING_BEHAVIOR_RE.search(segment.lower().replace("ё", "е")))
    return True, "ok"


PARENT_HEARING_INFERENCE_RE = re.compile(
    r"(?:увид\w*|пойм\w*|узна\w*|определ\w*|проверь\w*|проверя\w*|проверите|показыва\w*|"
    r"позволя\w*\s+(?:проверить|сделать\s+вывод)|"
    r"можно\s+(?:понять|определ\w*|узна\w*|проверить)).{0,120}"
    r"(?:слыш\w*|слух\w*|нарушени\w*\s+слух\w*)|"
    r"(?:слыш\w*|слух\w*|нарушени\w*\s+слух\w*).{0,120}(?:увид\w*|пойм\w*|узна\w*|определ\w*|"
    r"проверь\w*|проверя\w*|проверите|показыва\w*|"
    r"позволя\w*\s+(?:проверить|сделать\s+вывод)|"
    r"можно\s+(?:понять|определ\w*|узна\w*|проверить))|"
    r"означа\w*.{0,80}слух\w*\s+в\s+норм\w*|"
    r"(?:повторя\w*|называ\w*|произнос\w*|произнош\w*).{0,120}(?:"
    r"значит.{0,40}слух\w*|хорош\w*\s+слыш\w*|потер\w*\s+слух\w*\s+исключ\w*|"
    r"слух\w*\s+в\s+норм\w*|(?:снижени|нарушени)\w*\s+слух\w*\s+нет)",
    re.IGNORECASE,
)
PARENT_HEARING_NEGATED_INFERENCE_RE = re.compile(
    r"(?:\bне\s+|\bнельзя\s+(?:\w+\s+){0,4}|\bневозможно\s+(?:\w+\s+){0,4})$",
    re.IGNORECASE,
)
PARENT_HEARING_INFERENCE_ACTION_RE = re.compile(
    r"(?:увид\w*|пойм\w*|узна\w*|определ\w*|проверь\w*|проверя\w*|проверите|"
    r"показыва\w*|позволя\w*|означа\w*)",
    re.IGNORECASE,
)


def _validate_parent_hearing_inference_output(text: str) -> Tuple[bool, str]:
    for line in (text or "").splitlines():
        stripped = line.strip()
        if re.match(r"^🔴\s*Миф\s*:", stripped, re.IGNORECASE):
            continue
        for sentence in (part.strip() for part in re.split(r"[.!?;]+", stripped) if part.strip()):
            for inference in PARENT_HEARING_INFERENCE_RE.finditer(sentence):
                actions = list(PARENT_HEARING_INFERENCE_ACTION_RE.finditer(sentence[:inference.end()]))
                action_start = actions[-1].start() if actions else inference.start()
                if PARENT_HEARING_NEGATED_INFERENCE_RE.search(sentence[:action_start]):
                    continue
                return False, "parent_false_hearing_inference"
    return True, "ok"


PARENT_HEARING_SPECIALIST_ROUTING_REASON = "parent_hearing_specialist_routing"
PARENT_HEARING_HOME_OBSERVATION_REASON = "parent_hearing_home_observation_needs_disclaimer"
PARENT_HEARING_TOPIC_IDS = frozenset({"hearing_and_speech"})
PARENT_HEARING_LOGOPED_CHECK_RE = re.compile(
    r"(?:педиатр\w*\s+или\s+логопед\w*|логопед\w*\s+или\s+педиатр\w*)"
    r"\s*,?\s*(?:и|чтобы)\s+(?:провер\w*.{0,25}слух\w*|обслед\w*.{0,25}слух\w*)|"
    r"(?:провер\w*.{0,25}слух\w*|обслед\w*.{0,25}слух\w*)"
    r".{0,45}(?:у|с|к)\s+логопед\w*|"
    r"(?:к|у|с)\s+логопед\w*.{0,35}(?:для|чтобы)\s+"
    r"(?:провер\w*.{0,25}слух\w*|обслед\w*.{0,25}слух\w*)",
    re.IGNORECASE,
)
PARENT_HEARING_HOME_OBSERVATION_RE = re.compile(
    r"(?:назов\w*.{0,35}(?:имя|по\s+имени)|позов\w*.{0,35}(?:имя|по\s+имени|ребен\w*)|"
    r"изда\w*.{0,35}(?:звук\w*|шум\w*)|проигра\w*.{0,35}звук\w*|"
    r"постуч\w*.{0,40}(?:колокольчик\w*|погремушк\w*)|"
    r"позвен\w*.{0,40}(?:колокольчик\w*|погремушк\w*))"
    r".{0,180}(?:понаблюда\w*|наблюда\w*|реагир\w*|реакц\w*|"
    r"поворачива\w*|поверн\w*|отклик\w*)",
    re.IGNORECASE,
)
PARENT_HEARING_JOINT_REFERRAL_CONTEXT = (
    r"(?:вместе|совместно)\s+с\s+(?:врачом|педиатром|аудиологом|сурдологом|лор-врачом)"
)
PARENT_HEARING_HOME_REFERRAL_DECISION_RE = re.compile(
    r"\b(?:(?:сможете|можете|можно)\s+"
    r"(?:самостоятельно\s+|сами\s+|(?P<joint>" + PARENT_HEARING_JOINT_REFERRAL_CONTEXT + r")\s+)?"
    r"(?:решить|определить|понять)|решите|определите|поймете)"
    r"[^.!?;]{0,45}?(?:(?:нужен|нужна|нужно|требу\w*)[^.!?;]{0,30}?"
    r"(?:визит\w*|обращени\w*)|стоит\s+ли\s+обращаться)"
    r"[^.!?;]{0,40}?(?:специалист\w*|врач\w*|аудиолог\w*)",
    re.IGNORECASE,
)
PARENT_HEARING_JOINT_REFERRAL_PREFIX_RE = re.compile(
    r"(?:(?:и|а|затем|тогда)\s+)?(?:вы\s+)?"
    + PARENT_HEARING_JOINT_REFERRAL_CONTEXT + r"(?:\s+вы)?",
    re.IGNORECASE,
)
PARENT_HEARING_INDEPENDENT_REFERRAL_RE = re.compile(
    r"\b(?:самостоятельно|сами|без\s+(?:врача|педиатра|аудиолога|сурдолога))\b",
    re.IGNORECASE,
)
PARENT_HEARING_NONDIAGNOSTIC_OBSERVATION_RE = re.compile(
    r"(?:не\s+(?:явля\w*.{0,20})?провер\w*.{0,45}слух\w*|"
    r"не\s+позволя\w*.{0,45}(?:вывод\w*|судить).{0,45}слух\w*|"
    r"не\s+означа\w*.{0,45}слух\w*\s+в\s+норм\w*|"
    r"не\s+дела\w*.{0,45}вывод\w*.{0,45}слух\w*|"
    r"(?:один|одна|одно|единичн\w*|эта|так\w*)(?:\s+\w+){0,2}\s+"
    r"(?:реакц\w*|эпизод\w*|наблюдени\w*).{0,70}"
    r"(?:ничего\s+не\s+доказ\w*|не\s+подтвержда\w*|не\s+исключа\w*))",
    re.IGNORECASE,
)


def _is_parent_hearing_context(evidence_text: str = "", topic_id: str = "") -> bool:
    topic = (topic_id or "").strip().lower()
    if topic in PARENT_HEARING_TOPIC_IDS:
        return True
    return "hearing" in _myth_fact_families(evidence_text or "")


def _validate_parent_hearing_guidance_output(
    text: str,
    evidence_text: str = "",
    topic_id: str = "",
) -> Tuple[bool, str]:
    if not _is_parent_hearing_context(evidence_text, topic_id):
        return True, "ok"

    non_myth = "\n".join(
        line
        for line in (text or "").splitlines()
        if not re.match(r"^\s*🔴\s*Миф\s*[:：]", line, flags=re.IGNORECASE)
    )
    blob = _normalize_scan_text(non_myth)

    if PARENT_HEARING_LOGOPED_CHECK_RE.search(blob):
        return False, PARENT_HEARING_SPECIALIST_ROUTING_REASON

    home_observation = PARENT_HEARING_HOME_OBSERVATION_RE.search(blob)
    if home_observation:
        for decision in PARENT_HEARING_HOME_REFERRAL_DECISION_RE.finditer(
            blob, home_observation.end()
        ):
            # Keep exceptions local to this decision, not to the whole post.
            prefix = re.split(r"[.!?;,:]", blob[:decision.start()])[-1]
            if PARENT_HEARING_NEGATED_INFERENCE_RE.search(prefix):
                continue
            joint = decision.group("joint") or PARENT_HEARING_JOINT_REFERRAL_PREFIX_RE.fullmatch(
                prefix.strip()
            )
            if joint and not PARENT_HEARING_INDEPENDENT_REFERRAL_RE.search(decision.group()):
                continue
            return False, "parent_false_hearing_inference"

    if home_observation and not PARENT_HEARING_NONDIAGNOSTIC_OBSERVATION_RE.search(blob):
        return False, PARENT_HEARING_HOME_OBSERVATION_REASON

    return True, "ok"


def _evidence_is_predominantly_english(evidence_text: str) -> bool:
    cleaned = re.sub(r"https?://\S+|www\.\S+|\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b", " ", evidence_text or "", flags=re.IGNORECASE)
    latin = len(re.findall(r"[A-Za-z]", cleaned))
    cyrillic = len(re.findall(r"[А-Яа-яЁё]", cleaned))
    return latin >= 80 and latin > max(20, cyrillic * 1.5)


def _validate_cross_language_sound_output(text: str, evidence_text: str) -> Tuple[bool, str]:
    if not _evidence_is_predominantly_english(evidence_text):
        return True, "ok"
    content = _parent_phoneme_content(text)
    if re.search(
        r"(?:звук\w*|фонем\w*|произнош\w*|произнес\w*|повтор\w*\s+звук|слова\s+со\s+звуком|"
        r"целев\w*\s+звук|потрениру\w*\s+звук)"
        r".{0,35}\[\s*[а-яё]{1,3}\s*\]",
        content,
        re.IGNORECASE,
    ):
        return False, "parent_cross_language_sound_norm"
    evidence_lower = (evidence_text or "").lower()
    sound_context = re.compile(
        r"(?:\bзвук\w*|фонем\w*|целев\w*\s+звук\w*|слова\s+со\s+звуком|"
        r"потрениру\w*\s+звук\w*|произнош\w*\s+звук\w*)",
        re.IGNORECASE,
    )
    sound_example_marker = re.compile(
        r"(?:слова\s+со\s+звуком\s*:|подберите\s+слова\s*:?|"
        r"потрениру\w*\s+звук\w*\s+в\s+словах\s*:|"
        r"\bслова\s*:|примеры\s+слов(?:\s+для\s+звука)?\s*:|например\s*:)",
        re.IGNORECASE,
    )
    for block in (line.strip() for line in content.splitlines() if line.strip()):
        if not sound_context.search(block):
            continue
        for marker in sound_example_marker.finditer(block):
            tail = re.split(r"[.!?;]", block[marker.end():], maxsplit=1)[0]
            list_tail = re.sub(r"^\s*(?:слова\s+)?", "", tail, flags=re.IGNORECASE)
            quoted_list = re.match(
                r"([«\"“][^»\"”]+[»\"”](?:\s*,\s*[«\"“][^»\"”]+[»\"”]){1,4})",
                list_tail,
            )
            quoted_groups = (
                re.findall(r"[«\"“]([^»\"”]+)[»\"”]", quoted_list.group(1))
                if quoted_list
                else []
            )
            candidates = [
                word.lower()
                for group in quoted_groups
                for word in re.findall(r"[А-Яа-яЁё]{2,}", group)
            ]
            if not candidates:
                comma_list = re.match(
                    r"([А-Яа-яЁё]{2,}(?:\s*,\s*[А-Яа-яЁё]{2,}){1,4})(?:\s*$)",
                    list_tail,
                )
                candidates = (
                    re.findall(r"[А-Яа-яЁё]{2,}", comma_list.group(1).lower())
                    if comma_list
                    else []
                )
            if candidates and any(word not in evidence_lower for word in candidates):
                return False, "parent_cross_language_sound_norm"
    for sentence in (part.strip() for part in re.split(r"(?<=[.!?;])\s+|\n", content) if part.strip()):
        has_sound_term = re.search(r"(?:звук\w*|фонем\w*|произнош\w*)", sentence, re.IGNORECASE)
        has_age_term = re.search(r"(?:возраст\w*|год\w*|лет|месяц\w*)", sentence, re.IGNORECASE)
        has_normative_term = re.search(
            r"(?:долж\w*|формиру\w*|появля\w*|осваива\w*|сформирован\w*)",
            sentence,
            re.IGNORECASE,
        )
        is_language_caveat = re.search(
            r"(?:нельзя.{0,45}перенос|не\s+перенос|зависит\s+от\s+язык|"
            r"в\s+разн\w*\s+язык\w*.{0,80}разн\w*\s+(?:время|возраст))",
            sentence,
            re.IGNORECASE,
        )
        if has_sound_term and has_age_term and has_normative_term and not is_language_caveat:
            return False, "parent_cross_language_sound_norm"
    return True, "ok"


def _validate_parent_numbered_steps(text: str) -> Tuple[bool, str]:
    numbers = []
    for line in (text or "").splitlines():
        if re.match(r"^\s*👶\s*Возраст\s*:", line, re.IGNORECASE):
            continue
        match = re.match(r"^\s*(\d+)[.)]\s+", line)
        if match:
            numbers.append(match.group(1))
    if len(numbers) > 4:
        return False, "parent_too_many_numbered_steps"
    return True, "ok"


# Operational cutoff for the guard below, in months. It is not a school-entry
# policy and encodes no claim about any country's school system: it is simply a
# deliberately conservative bound chosen to catch the observed infant/toddler
# contradiction and nothing wider. An age line whose upper bound reaches this
# value or beyond is left entirely alone by the guard.
QUESTION_WEEK_MIN_SCHOOL_ATTENDANCE_MONTHS = 36

# The one shape the guard recognises: the question binds current school
# attendance to the generic target child the post is about -- "если (ваш)
# ребенок (уже) учится в школе / ходит в школу / посещает школу". The subject is
# part of the pattern on purpose. A bare attendance phrase would also match a
# question about a different child ("если старший ребенок учится в школе", "если
# старшая сестра уже в школе"), and a bare noun would match "школьник" inside a
# sibling clause -- none of which contradicts the target child's age. Matched
# against the "Вопрос недели" line only, in its "ё"-normalised form, which is why
# the subject is spelled "ребенок". Anything this pattern does not recognise,
# including negated and future wording ("если ребенок еще не учится в школе",
# "когда ребенок пойдет в школу") and any phrasing naming another child, simply
# fails open: an unrecognised wording is never worth rejecting a coherent post.
QUESTION_WEEK_TARGET_CHILD_AT_SCHOOL_RE = re.compile(
    r"\bесли\s+(?:ваш\s+)?ребенок\s+(?:уже\s+)?"
    r"(?:учится\s+в\s+школе|ходит\s+в\s+школу|посещает\s+школу)\b",
    re.IGNORECASE,
)


def _validate_question_week_age_question_context(text: str) -> Tuple[bool, str]:
    """Refuse a question_week post whose age line contradicts its own question.

    Run 36144439258 published "👶 Возраст: 2 месяца" beside a question whose
    premise is that the child already attends school in another language. Both
    facts are present in the HaBilNet evidence -- the 2-month picture-book
    anchor and the school-language question -- so every existing age validator
    accepts the pair: the age is grounded, and nothing asks an infant to speak.
    What is contradictory is the pair itself, not either half.

    The guard is therefore narrow on purpose, and the contradiction it looks for
    is between the age of the target child and the school status of that same
    target child. It fires only when both hold: the age line resolves to an
    upper bound below `QUESTION_WEEK_MIN_SCHOOL_ATTENDANCE_MONTHS`, and the
    "Вопрос недели" line explicitly binds current school attendance to the
    generic target child. Everything else is left exactly as it was -- an infant
    age with infant guidance, a question about an older sibling who is at school,
    negated or future school wording, a question about a "дошкольник", a school
    question beside a school-age line, or the word "школа" anywhere outside the
    question line. The caller applies this only for
    `rubric_format == "question_week"`.
    """

    parsed = _parse_parent_age_range(text)
    if not parsed or parsed.max_months is None:
        return True, "ok"
    if parsed.max_months >= QUESTION_WEEK_MIN_SCHOOL_ATTENDANCE_MONTHS:
        return True, "ok"

    match = re.search(
        r"(?im)^[ \t]*❓\s*Вопрос недели\s*[:：](?P<value>[^\r\n]*)$",
        text or "",
    )
    if not match:
        return True, "ok"
    question = (match.group("value") or "").strip().replace("ё", "е")
    if not question:
        return True, "ok"

    if QUESTION_WEEK_TARGET_CHILD_AT_SCHOOL_RE.search(question):
        return False, "question_week_age_question_context_mismatch"
    return True, "ok"


def _validate_question_week_output(text: str) -> Tuple[bool, str]:
    out = (text or "").strip()
    lines = _extract_nonempty_lines(out)
    if not lines:
        return False, "question_week_empty"

    if not re.search(r"^❓\s*Вопрос недели\s*[:：]?", out, flags=re.IGNORECASE | re.MULTILINE):
        return False, "question_week_missing_question"

    if not re.search(
        r"^🧩\s*Что попробовать сегодня\s*[:：]?",
        out,
        flags=re.IGNORECASE | re.MULTILINE,
    ):
        return False, "question_week_missing_action"

    if not re.search(
        r"^💡\s*Что это да[её]т\s*[:：]?",
        out,
        flags=re.IGNORECASE | re.MULTILINE,
    ):
        return False, "question_week_missing_benefit"

    action = _extract_section_after_header(
        out,
        r"^🧩\s*Что попробовать сегодня\s*[:：]?\s*",
        [
            r"^💡",
            r"^Источник\s*:",
            r"^🔗",
            r"^#",
            r"^👶",
            r"^❓",
        ],
    )

    if len(action.strip()) < 35:
        return False, "question_week_empty_action"

    if action.rstrip().endswith(("...", "…")):
        return False, "question_week_truncated_action"

    benefit = _extract_section_after_header(
        out,
        r"^💡\s*Что это да[её]т\s*[:：]?\s*",
        [
            r"^Источник\s*:",
            r"^🔗",
            r"^#",
            r"^👶",
            r"^❓",
            r"^🧩",
        ],
    )

    if benefit.rstrip().endswith(("...", "…")):
        return False, "question_week_truncated_benefit"

    benefit_clean = benefit.strip()
    if len(benefit_clean) < 20:
        return False, "question_week_empty_benefit"

    if benefit_clean.lower().replace("ё", "е").startswith("что это дает"):
        return False, "question_week_empty_benefit"

    if "..." in out or "…" in out:
        return False, "question_week_ellipsis_truncation"

    return True, "ok"


def _validate_output(
    text: str,
    day_key: str = "",
    rubric_format: str = "",
    audience: str = "",
    evidence_text: str = "",
    topic_id: str = "",
    topic_detection_text: str = "",
) -> Tuple[bool, str]:
    out = (text or "").strip()
    if not out:
        return False, "empty"

    dk = (day_key or "").strip().upper()
    rf = (rubric_format or "").strip().lower()
    aud = (audience or "").strip().lower()

    if rf in PARENT_CONTENT_FORMATS:
        ok, reason = _validate_parent_structural_field_completeness(out, rf)
        if not ok:
            return False, reason

    if rf == "age_norms":
        ok, reason = _validate_age_norms_numeric_age(out)
        if not ok:
            return False, reason

    if rf == "myth_fact":
        ok, reason = _validate_myth_fact_output(out, evidence_text, topic_id=topic_id)
        if not ok:
            return False, reason

    if rf in PARENT_ORAL_SAFETY_FORMATS:
        ok, reason = _validate_parent_oral_safety_output(out)
        if not ok:
            return False, reason

    if rf in PARENT_RUSSIAN_PHONEME_FORMATS:
        ok, reason = _validate_parent_russian_phoneme_notation_output(out)
        if not ok:
            return False, reason

    if rf in PARENT_CONTENT_FORMATS:
        for validator in (
            lambda value: _validate_parent_age_evidence_output(value, evidence_text),
            lambda value: _validate_parent_modality_fidelity_output(value, evidence_text),
            _validate_parent_age_range_width,
            _validate_parent_age_action_fit,
            _validate_parent_hearing_inference_output,
            lambda value: _validate_parent_hearing_guidance_output(
                value,
                evidence_text=evidence_text,
                topic_id=topic_id,
            ),
            _validate_parent_diagnostic_role_output,
            lambda value: _validate_cross_language_sound_output(value, evidence_text),
            lambda value: _validate_parent_title_status_label_output(value, evidence_text),
            _validate_parent_numbered_steps,
        ):
            ok, reason = validator(out)
            if not ok:
                return False, reason

    ok, reason = _validate_politeness_title(out)
    if not ok:
        return False, reason

    if dk == "FR" or rf == "question_week":
        ok, reason = _validate_question_week_output(out)
        if not ok:
            return ok, reason

    # Strictly question_week, unlike the Friday-or-question_week structural
    # check above: this guard is about the ❓ question line's own premise, so it
    # must not reach any other rubric that happens to publish on a Friday.
    if rf == "question_week":
        ok, reason = _validate_question_week_age_question_context(out)
        if not ok:
            return False, reason

    if dk == "FR" or rf == "question_week":
        min_len = 200
    elif dk == "SU" or rf in ("age_norms", "pro_friendly"):
        min_len = 220
    else:
        min_len = 260
    if len(out) < min_len:
        return False, "too_short"

    banned = _contains_banned(out)
    if banned:
        return False, f"banned_phrase:{banned}"

    if _has_template_leak(out):
        return False, "template_leak"

    if aud != "pros":
        ok, reason = _validate_parent_safety_output(out)
        if not ok:
            return False, reason

    grounded, grounding_reason = validate_evidence_grounding(out, evidence_text, rf)
    if not grounded:
        if dk == "TH" or rf in {"bilingual_parents", "thematic_parents"}:
            if rf == "thematic_parents":
                return False, "thematic_unsupported_mechanism"
            return False, "bilingual_unsupported_mechanism"
        return False, grounding_reason

    if dk == "MO" or rf == "tip_of_day":
        result = _validate_tip_of_day_output(out)
        if not result[0]:
            return result
        return _validate_parent_observable_benefit_output(out)

    if rf == "thematic_parents":
        result = _validate_thematic_output(
            out,
            evidence_text,
            topic_id=topic_id,
            topic_detection_text=topic_detection_text,
        )
        if not result[0]:
            return result
        return _validate_parent_observable_benefit_output(out, thematic=True)

    if dk == "TH" or rf == "bilingual_parents":
        result = _validate_bilingual_output(out, evidence_text)
        if not result[0]:
            return result
        return _validate_parent_observable_benefit_output(out)

    if dk == "SU" or rf == "age_norms":
        result = _validate_age_norms_output(out)
        if not result[0]:
            return result
        if rf == "age_norms":
            result = _validate_age_norms_editorial_coherence(out)
            if not result[0]:
                return result
        return _validate_parent_observable_benefit_output(out)

    if rf == "pro_friendly":
        return _validate_pro_output(out, evidence_text)

    if rf in PARENT_CONTENT_FORMATS:
        return _validate_parent_observable_benefit_output(out)

    return True, "ok"


def _clip_text_for_structure(text: str, max_chars: int) -> str:
    s = norm_space(text)
    if len(s) <= max_chars:
        return s

    cut = s[:max_chars].rstrip(" ,;:-")
    boundary = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
    if boundary >= max_chars * 0.55:
        return cut[: boundary + 1].strip()

    if " " in cut:
        cut = cut[: cut.rfind(" ")].rstrip(" ,;:-")

    return (cut + "…").strip()


def _is_pro_heading_line(line: str) -> bool:
    low = line.strip().lower().replace("ё", "е")
    return (
        low.startswith("👩‍⚕️ аудитория:")
        or low.startswith("аудитория:")
        or low.startswith("🎯 цель")
        or low.startswith("🧰 материалы")
        or low.startswith("🔁 как провести")
        or low.startswith("✅ на что смотреть")
        or low.startswith("💡 вариант усложнения")
        or low in {"введение", "коротко", "суть"}
        or low in {"главные выводы", "главный вывод", "выводы", "что важно"}
        or low in {"практическое применение", "практика", "как применить", "что взять в работу"}
        or low.startswith("💡 что это дает")
        or low.startswith("💡 что это даёт")
    )


def _split_sentences_for_structure(text: str) -> List[str]:
    s = norm_space(text)
    if not s:
        return []
    parts = re.split(r"(?<=[.!?])\s+", s)
    return [p.strip() for p in parts if p.strip()]


def _pro_section(text: str, header_pattern: str) -> str:
    return _extract_section_after_header(
        text,
        header_pattern,
        [
            r"^👩‍⚕️",
            r"^🎯",
            r"^🧰",
            r"^🔁",
            r"^✅",
            r"^💡",
            r"^Источник\s*:",
            r"^🔗",
            r"^#",
            r"^Введение\s*$",
            r"^Главные выводы\s*$",
            r"^Практическое применение\s*$",
            r"^Выводы\s*$",
            r"^Суть\s*$",
        ],
    )


def _pro_skill_from_text(text: str) -> str:
    blob = _normalize_scan_text(text)
    rules = [
        ("фонематический слух", ["фонемат", "звук", "звука", "слух", "слыш"]),
        ("артикуляция", ["артикуля", "язык", "губ", "зеркал", "уклад"]),
        ("слоговая структура", ["слог", "слогов", "ритм слова"]),
        ("словарь", ["словар", "лексик", "назван", "предмет"]),
        ("фразовая речь", ["фраз", "предложен", "ответ"]),
        ("грамматический строй", ["граммат", "падеж", "род ", "число", "окончан"]),
        ("дыхание", ["дых", "выдох", "воздушн", "дуть"]),
        ("связная речь", ["связн", "пересказ", "рассказ", "истори"]),
    ]
    for skill, probes in rules:
        if any(probe in blob for probe in probes):
            return skill
    return "фразовая речь"


def _normalize_pro_structure(text: str) -> str:
    """Normalize pro_friendly layout without inventing missing method details."""
    lines = _extract_nonempty_lines(text)
    if not lines:
        return text

    if not all(_find_line(lines, heading) for heading in PRO_REQUIRED_HEADINGS):
        return text.strip()

    normalized: List[str] = []
    previous_blank = False
    for raw in (text or "").replace("\r\n", "\n").split("\n"):
        line = raw.rstrip()
        if not line.strip():
            if normalized and not previous_blank:
                normalized.append("")
            previous_blank = True
            continue
        normalized.append(line)
        previous_blank = False

    return "\n".join(normalized).strip()


# -----------------------
# Provider config / throttle / backoff
# -----------------------

LLM_CALL_DELAY_SEC = float(os.getenv("LLM_CALL_DELAY_SEC", "2.0"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "5"))
LLM_BACKOFF_MIN = float(os.getenv("LLM_BACKOFF_MIN", "15"))
LLM_BACKOFF_MAX = float(os.getenv("LLM_BACKOFF_MAX", "120"))

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_GROQ_FALLBACK_MODEL = "openai/gpt-oss-20b"
DEFAULT_GEMINI_MODEL = "gemini-3.7-flash"
DEFAULT_GEMINI_FALLBACK_MODEL = "gemini-2.5-flash"
GROQ_MODEL = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
GROQ_FALLBACK_MODEL = (
    os.getenv("GROQ_FALLBACK_MODEL", DEFAULT_GROQ_FALLBACK_MODEL).strip()
    or DEFAULT_GROQ_FALLBACK_MODEL
)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
GEMINI_FALLBACK_MODEL = (
    os.getenv("GEMINI_FALLBACK_MODEL", DEFAULT_GEMINI_FALLBACK_MODEL).strip()
    or DEFAULT_GEMINI_FALLBACK_MODEL
)

_throttle_lock = asyncio.Lock()
_next_allowed_ts = 0.0
_gemini_region_blocked = False
_gemini_quota_exhausted = False


def _unique_nonempty_models(*models: str) -> List[str]:
    items: List[str] = []
    for model in models:
        model = (model or "").strip()
        if model and model not in items:
            items.append(model)
    return items


def _parse_model_list(raw: str, *fallback_models: str) -> List[str]:
    return _unique_nonempty_models(
        *((part.strip() for part in (raw or "").split(","))),
        *fallback_models,
    )


GROQ_MODELS = _unique_nonempty_models(GROQ_MODEL, GROQ_FALLBACK_MODEL)
GEMINI_MODELS = _parse_model_list(
    os.getenv("GEMINI_MODELS", ""),
    GEMINI_MODEL,
    GEMINI_FALLBACK_MODEL,
)


class _TextBudgetExceeded(RuntimeError):
    """A suppressed operation is a failure, never a valid model result."""


@dataclass
class _TextBudget:
    safe_deadline: float
    phase: str = ""
    phase_deadline: float = 0.0
    suppressed: bool = False

    def enter(self, provider: str) -> None:
        if self.phase != provider:
            if self.phase == "groq" and (self.suppressed or time.monotonic() >= self.phase_deadline):
                print("[LLM][budget] groq -> gemini reason=deadline", flush=True)
            self.phase = provider
            self.suppressed = False
            self.phase_deadline = min(
                self.safe_deadline, time.monotonic() + (85.0 if provider == "groq" else 90.0)
            )
            print(f"[LLM][budget] phase={provider} remaining={self.remaining():.3f}", flush=True)

    def remaining(self, model: str = "") -> float:
        deadline = self.phase_deadline
        if self.phase == "gemini" and model == GEMINI_MODELS[0] and len(GEMINI_MODELS) > 1:
            deadline -= 30.0
        return max(0.0, deadline - time.monotonic())


_TEXT_BUDGET: ContextVar[Optional[_TextBudget]] = ContextVar("text_candidate_budget", default=None)
# Set by the publisher only for a question_week candidate whose evidence covers
# the reader question's topic; empty means the automatic question_week prompt.
READER_QUESTION: ContextVar[str] = ContextVar("reader_question", default="")


def _budget_remaining(operation: str, model: str = "", duration: float = 0.0) -> float:
    budget = _TEXT_BUDGET.get()
    if budget is None:
        return float("inf")
    remaining = budget.remaining(model)
    if remaining <= duration:
        budget.suppressed = True
        print(f"[LLM][budget] {operation}_suppressed reason=deadline phase={budget.phase} remaining={remaining:.3f}", flush=True)
        raise _TextBudgetExceeded(f"{budget.phase}_{operation}_deadline")
    return remaining


async def _budget_attempt(url: str, headers: Dict[str, str], payload: Dict, model: str):
    if _TEXT_BUDGET.get() is None:
        await _throttle()
        return await _post_json(url, headers, payload, timeout=80)
    try:
        await asyncio.wait_for(_throttle(model), timeout=_budget_remaining("throttle", model))
        timeout = min(80.0, _budget_remaining("transport", model))
        print(f"[LLM][budget] model={model} effective_timeout={timeout:.3f}", flush=True)
        # requests' timeout alone is not a total elapsed-time ceiling.
        response = await asyncio.wait_for(_post_json(url, headers, payload, timeout=timeout), timeout=timeout)
        _budget_remaining("transport_result", model)
        return response
    except (asyncio.TimeoutError, requests.Timeout) as exc:
        budget = _TEXT_BUDGET.get()
        budget.suppressed = True
        raise _TextBudgetExceeded("transport_deadline") from exc


async def _budget_backoff(wait: float, model: str) -> None:
    remaining = _budget_remaining("backoff", model, wait)
    if _TEXT_BUDGET.get() is None:
        await asyncio.sleep(wait)
    else:
        try:
            await asyncio.wait_for(asyncio.sleep(wait), timeout=remaining)
        except asyncio.TimeoutError as exc:
            raise _TextBudgetExceeded("backoff_deadline") from exc
    _budget_remaining("retry", model)


async def _text_provider_call(provider: str, prompt: str, api_key: str, *, repair: bool = False) -> str:
    budget = _TEXT_BUDGET.get()
    call = groq_chat if provider == "groq" else gemini_generate
    if budget is None:
        return await call(prompt, api_key)
    budget.enter(provider)
    remaining = _budget_remaining("repair" if repair else "generation")
    try:
        # Stay in this task: P2D provider ContextVar updates must reach validation.
        async with asyncio.timeout(remaining):
            result = await call(prompt, api_key)
        _budget_remaining("result")
        return result
    except asyncio.TimeoutError as exc:
        budget.suppressed = True
        raise _TextBudgetExceeded(f"{provider}_phase_deadline") from exc


async def _throttle(model: str = "") -> None:
    global _next_allowed_ts
    async with _throttle_lock:
        now = time.time()
        if now < _next_allowed_ts:
            wait = _next_allowed_ts - now
            _budget_remaining("throttle", model, duration=wait)
            await asyncio.sleep(wait)
        _next_allowed_ts = time.time() + LLM_CALL_DELAY_SEC


def _is_quota_error(status: int, text: str) -> bool:
    t = (text or "").lower()
    return status == 429 or any(k in t for k in ["too many requests", "rate limit", "quota", "resource_exhausted"])


def _is_confirmed_gemini_quota_error(status: int, text: str) -> bool:
    t = (text or "").lower()
    return status == 429 and any(
        marker in t for marker in ("too many requests", "rate limit", "quota", "resource_exhausted")
    )


def _is_temporary_error(status: int, text: str) -> bool:
    t = (text or "").lower()
    return status in (500, 502, 503, 504) or "overloaded" in t or "temporarily unavailable" in t


def _is_model_not_available(status: int, text: str) -> bool:
    t = (text or "").lower()
    return (
        status in (400, 404)
        and (
            "model" in t
            or "not found" in t
            or "decommissioned" in t
            or "unsupported" in t
            or "does not exist" in t
        )
    )


def _is_gemini_region_block(text: str) -> bool:
    t = (text or "").lower()
    return "user location is not supported" in t or "location is not supported" in t


def gemini_text_provider_status(api_key: str = "") -> str:
    if _gemini_quota_exhausted:
        return "quota_exhausted"
    return "available" if (api_key or "").strip() else "unavailable"


async def _post_json(url: str, headers: Dict[str, str], payload: Dict, timeout: int = 70) -> requests.Response:
    def _do() -> requests.Response:
        return requests.post(url, headers=headers, json=payload, timeout=timeout)

    return await asyncio.to_thread(_do)


async def groq_chat(prompt: str, api_key: str) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    last_err = ""
    for model in GROQ_MODELS:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        }

        try:
            for attempt in range(1, LLM_MAX_RETRIES + 1):
                _budget_remaining("retry" if attempt > 1 else "model_transition", model)
                resp = await _budget_attempt(url, headers, payload, model)

                if resp.status_code == 200:
                    j = resp.json()
                    print(f"[LLM][groq] selected model={model}", flush=True)
                    return (j["choices"][0]["message"]["content"] or "").strip()

                txt = resp.text or ""
                last_err = f"{model} -> {resp.status_code}: {txt[:240]}"

                if _is_model_not_available(resp.status_code, txt):
                    print(f"[LLM][groq] skip unavailable model={model} status={resp.status_code}", flush=True)
                    break

                if _is_quota_error(resp.status_code, txt) or _is_temporary_error(resp.status_code, txt):
                    base = random.uniform(LLM_BACKOFF_MIN, LLM_BACKOFF_MIN * 2.0)
                    wait = min(LLM_BACKOFF_MAX, base * (2 ** (attempt - 1)))
                    wait = wait * random.uniform(0.85, 1.15)
                    if attempt < LLM_MAX_RETRIES:
                        await _budget_backoff(wait, model)
                        continue
                    print(f"[LLM][groq] exhausted retries model={model} status={resp.status_code}", flush=True)
                    break

                resp.raise_for_status()

        except _TextBudgetExceeded as exc:
            print(f"[LLM][budget] model={model} retry_suppressed reason=deadline", flush=True)
            raise _TextBudgetExceeded(f"{exc}; previous={last_err}") from exc

    raise RuntimeError(f"groq_failed_after_fallbacks:{last_err}")


async def gemini_generate(prompt: str, api_key: str) -> str:
    global _gemini_region_blocked, _gemini_quota_exhausted
    if _gemini_region_blocked:
        raise RuntimeError("gemini_disabled_region")
    if _gemini_quota_exhausted:
        print("[LLM][gemini] skipped reason=gemini_quota_exhausted_cached", flush=True)
        raise RuntimeError("gemini_quota_exhausted_cached")

    last_err = ""
    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
        payload = {"contents": [{"parts": [{"text": prompt}]}]}

        try:
            for attempt in range(1, LLM_MAX_RETRIES + 1):
                _budget_remaining("retry" if attempt > 1 else "model_transition", model)
                resp = await _budget_attempt(url, headers, payload, model)

                if resp.status_code == 200:
                    j = resp.json()
                    return (j["candidates"][0]["content"]["parts"][0]["text"] or "").strip()

                txt = resp.text or ""
                last_err = f"{model} -> {resp.status_code}: {txt[:240]}"

                if _is_gemini_region_block(txt):
                    _gemini_region_blocked = True
                    raise RuntimeError("gemini_blocked_region")

                if _is_confirmed_gemini_quota_error(resp.status_code, txt):
                    _gemini_quota_exhausted = True
                    print("[LLM][gemini] quota exhausted; disabling Gemini for the rest of this run", flush=True)
                    raise RuntimeError("gemini_quota_exhausted")

                if _is_model_not_available(resp.status_code, txt):
                    print(f"[LLM][gemini] skip unavailable model={model} status={resp.status_code}", flush=True)
                    break

                if _is_quota_error(resp.status_code, txt) or _is_temporary_error(resp.status_code, txt):
                    base = random.uniform(LLM_BACKOFF_MIN, LLM_BACKOFF_MIN * 2.0)
                    wait = min(LLM_BACKOFF_MAX, base * (2 ** (attempt - 1)))
                    wait = wait * random.uniform(0.85, 1.15)
                    if attempt < LLM_MAX_RETRIES:
                        await _budget_backoff(wait, model)
                        continue
                    print(f"[LLM][gemini] exhausted retries model={model} status={resp.status_code}", flush=True)
                    break

                resp.raise_for_status()

        except _TextBudgetExceeded as exc:
            print(f"[LLM][budget] model={model} retry_suppressed reason=deadline", flush=True)
            if model == GEMINI_MODELS[0] and len(GEMINI_MODELS) > 1:
                print("[LLM][budget] gemini primary -> fallback reason=30s_reserve", flush=True)
                continue
            raise _TextBudgetExceeded(f"{exc}; previous={last_err}") from exc

    raise RuntimeError(f"gemini_failed_after_fallbacks:{last_err}")


# -----------------------
# Prompt templates
# -----------------------

PRO_PREVALIDATED_GENERAL_NO_DATA_RULES = {
    "Если для практической методической карточки не хватает конкретных данных, верни НЕТ_ДАННЫХ.",
    "Если данных недостаточно или в тексте нет практической конкретики — верни строго одну строку: НЕТ_ДАННЫХ",
    "Если в EVIDENCE нет конкретного действия или упражнения/материала — верни НЕТ_ДАННЫХ.",
}

PRO_RISKY_MANUAL_SAFETY_ONLY_NO_DATA_RULE = (
    "Не предлагай рискованные ручные или внутриротовые действия: вводить зонд, шпатель, "
    "ложку или другой предмет в рот ребёнка, тянуть, давить или смещать язык, выполнять "
    "самостоятельный массаж языка, нёба или дёсен. Если EVIDENCE содержит только такие "
    "действия и не даёт безопасной альтернативы, верни НЕТ_ДАННЫХ."
)


def _remove_general_no_data_rules_for_prevalidated_evidence(prompt: str) -> str:
    return "\n".join(
        line
        for line in (prompt or "").splitlines()
        if line.strip() not in PRO_PREVALIDATED_GENERAL_NO_DATA_RULES
    )


def _common_rules(max_chars: int, allow_numbered_steps: bool = False) -> str:
    numbered_steps_rule = (
        "Для pro_friendly в блоке 🔁 Как провести: используй ровно три коротких шага: 1., 2., 3.; не добавляй шаг 4.\n"
        if allow_numbered_steps
        else "Не делай длинные нумерованные списки 1., 2., 3., 4.; для Telegram нужен короткий живой текст.\n"
    )
    return (
        "Ты — практикующий Логопед-дефектолог и сильный Telegram-редактор.\n"
        "Пиши по-русски.\n"
        f"Весь пост не должен превышать {max_chars} символов.\n"
        "Опирайся только на EVIDENCE ниже.\n"
        "Любое физиологическое, неврологическое, причинное, диагностическое или терапевтическое объяснение должно быть прямо поддержано EVIDENCE.\n"
        "Не придумывай, почему упражнение работает. Если механизм не объяснен в EVIDENCE, описывай только действие взрослого и наблюдаемую реакцию ребенка.\n"
        "Предпочитай наблюдаемые результаты механизмам: ребенок повторяет слово, выбирает картинку, показывает предмет или отвечает фразой.\n"
        "Если для практической методической карточки не хватает конкретных данных, верни НЕТ_ДАННЫХ.\n"
        "Упрощение фразы — временная подсказка, а не отказ от вежливости: взрослый может дать короткую модель и естественно показывать полную вежливую фразу.\n"
        "Если данных недостаточно или в тексте нет практической конкретики — верни строго одну строку: НЕТ_ДАННЫХ\n"
        "Опирайся преимущественно на перефразирование, не используй прямые цитаты из текста.\n"
        "Нельзя копировать длинные фразы из статьи.\n"
        "Нельзя печатать служебные слова EVIDENCE, ШАБЛОН и placeholders.\n"
        "Категорически запрещено использовать канцелярские фразы вроде: "
        "«развитие речи очень важно», «родители часто сталкиваются с проблемой», "
        "«создайте благоприятную среду», «это важный аспект общего развития».\n"
        "Никаких заголовков «Проблема», «Решение», «Результат», «Как сделать дома».\n"
        "Твоя задача — вытащить практическую суть: игру, упражнение, прием, последовательность действий, примеры слов, формулировки для родителя.\n"
        "Текст должен читаться как живой полезный пост человека, а не как доклад.\n"
        "Не ставь диагнозы и не назначай лечение.\n"
        f"{PRO_RISKY_MANUAL_SAFETY_ONLY_NO_DATA_RULE}\n"
        "Если прямо описываешь ребёнка, у которого пропал навык, есть вопросы к пониманию речи, ребёнок перестал говорить или долго нет прогресса, добавь спокойную фразу: «Если навык пропал, понимание речи вызывает вопросы или прогресса долго нет, стоит обсудить это с педиатром или логопедом и проверить слух.»\n"
        "Не используй Markdown и кодовые блоки.\n"
        "Никаких **жирных выделений**, ## заголовков, markdown-ссылок и markdown-разметки.\n"
        "Не выделяй слова звёздочками: все выделения позже делает код через Telegram HTML.\n"
        + numbered_steps_rule +
        "В самом конце текста выведи отдельной последней строкой 1 или 2 хештега, которые максимально точно отражают суть конкретной проблемы или упражнения в тексте.\n"
        "Используй формат вроде: #билингвизм #запуск_речи\n"
        "Никогда не пиши больше двух тематических хештегов.\n"
    )


def _ensure_source_and_link(
    text: str,
    source_domain: str,
    source_url: str,
) -> str:
    lines = [x.rstrip() for x in (text or "").replace("\r\n", "\n").split("\n")]
    while lines and not lines[-1].strip():
        lines.pop()

    has_source_line = any(re.match(r"^Источник:\s*\S.+$", x.strip(), re.IGNORECASE) for x in lines)
    has_link_line = any(x.strip().startswith("🔗 ") for x in lines)

    if not has_source_line:
        if lines and lines[-1].strip():
            lines.append("")
        lines.append(f"Источник: {source_domain}")

    if not has_link_line:
        lines.append(f"🔗 {source_url}")

    return "\n".join(lines).strip()


def _parent_evidence_fidelity_instruction(rubric_format: str, *, is_pro_format: bool) -> str:
    if is_pro_format or rubric_format not in {"thematic_parents", "question_week"}:
        return ""
    instruction = (
        "\nТОЧНОСТЬ ПЕРЕДАЧИ ИСТОЧНИКА:\n"
        "Сохраняй связанные действия выбранного приема в исходном порядке, включая предусмотренный EVIDENCE "
        "ответ взрослого на инициативу ребенка и повторный обмен репликами. "
        "Если для этого приема EVIDENCE задает длительность, верхнюю границу или условие окончания, сохрани их смысл: "
        "«до» не означает обязательное ожидание всего интервала. "
        "При сокращении убирай вводные слова и лишние примеры, а не существенные шаги и условия. "
        "Не добавляй отсутствующие в EVIDENCE действия, числа или ограничения.\n"
    )
    if rubric_format == "thematic_parents":
        return instruction + (
            "Если EVIDENCE связывает выбранные действия с домашним или первым языком, сохрани это условие в самих шагах "
            "даже при иной теме. Не добавляй языковое условие без опоры в EVIDENCE и не меняй заголовки формата.\n"
        )
    return instruction + (
        "Не приравнивай иностранные образовательные ступени к российским. В американском школьном контексте "
        "kindergarten передавай как школьный этап kindergarten перед первым классом, а не как российский детский сад. "
        "Если система образования неясна, сохрани исходное название без догадок о местном эквиваленте. "
        "Не выводи числовой возраст из ступени; согласуй заголовок, вопрос, ответ и домашний шаг с тем же контекстом EVIDENCE.\n"
    )


def _build_generation_prompt_raw(
    day_key: str,
    rubric_title: str,
    rubric_format: str,
    audience: str,
    title_suffix: str,
    source_domain: str,
    source_url: str,
    evidence_text: str,
    disclaimer: str,
    hashtags: List[str],
    max_chars: int,
    evidence_prevalidated: bool = False,
    topic_id: str = "",
    topic_title: str = "",
) -> str:
    aud = (audience or "parents").strip().lower()
    dk = (day_key or "").strip().upper()
    rf = (rubric_format or "").strip().lower()
    is_pro_format = aud == "pros" or rf == "pro_friendly"
    rules = _common_rules(max_chars, allow_numbered_steps=is_pro_format)
    rules += _topic_instruction(topic_id, topic_title)
    if not is_pro_format and rf in PARENT_RUSSIAN_PHONEME_FORMATS:
        rules += "\n" + PARENT_RUSSIAN_PHONEME_PROMPT_RULE + "\n"
    if not is_pro_format and rf in PARENT_CONTENT_FORMATS:
        rules += "\n" + PARENT_EDITORIAL_PROMPT_RULE + "\n"
    rules += _parent_evidence_fidelity_instruction(rf, is_pro_format=is_pro_format)
    if evidence_prevalidated:
        rules = _remove_general_no_data_rules_for_prevalidated_evidence(rules)

    if aud == "pros":
        template = (
            "Первая строка — короткое конкретное название метода, игры или приема, до 90 символов.\n"
            "Не используй Markdown и не выделяй слова звёздочками.\n"
            "Не начинай с диагноза или пугающей клинической формулировки.\n"
            "Пиши как практическую карточку методики: цель, материалы, протокол, критерий наблюдения.\n"
            "Не используй заголовки Введение, Главные выводы, Практическое применение, Коротко, Суть, Выводы.\n\n"
            "👩‍⚕️ Аудитория: специалисты\n\n"
            "🎯 Цель:\n"
            "1 предложение с конкретным навыком: фонематический слух, артикуляция, слоговая структура, словарь, "
            "фразовая речь, грамматический строй, дыхание или связная речь.\n\n"
            "🧰 Материалы:\n"
            "1 короткая строка: карточки, предметы, зеркало, мяч, картинки, фишки, таймер — только то, что подходит.\n\n"
            "🔁 Как провести:\n\n"
            "1. Конкретное действие специалиста.\n"
            "2. Конкретная инструкция ребёнку.\n"
            "3. Как отметить или исправить ответ.\n\n"
            "✅ На что смотреть:\n"
            "1 предложение с наблюдаемым критерием: ребёнок различает звук, повторяет слово, удерживает артикуляцию, "
            "отвечает фразой или выбирает нужную картинку.\n\n"
            "💡 Вариант усложнения:\n"
            "1 практическая вариация, не общий benefit.\n\n"
            f"Источник: {source_domain}\n"
            f"🔗 {source_url}\n"
        )
        return (
            rules
            + "\nРОЛЬ:\nТы — практикующий Логопед-дефектолог и редактор профессиональной, но понятной Telegram-рубрики.\n"
            + "Твоя задача — не академический конспект, а короткая практическая карточка метода для занятия.\n"
            + "Строй карточку только из EVIDENCE. Не достраивай недостающие материалы, шаги, таймеры, уровни, режимы, количество повторов или этапы прогрессии.\n"
            + "Если в EVIDENCE нет конкретного действия или упражнения/материала — верни НЕТ_ДАННЫХ.\n"
            + "Если действие и упражнение описаны, но отдельный критерий наблюдения прямо не сформулирован, "
            + "заполни блок «✅ На что смотреть» только непосредственной наблюдаемой реакцией ребёнка, "
            + "которая прямо следует из задания: повторяет ли слово, выбирает ли изображение, различает ли звук, "
            + "называет ли предмет, выполняет ли инструкцию или соединяет ли элементы. Если такой критерий не следует из EVIDENCE, не добавляй неподтверждённую реакцию. "
            + "Не придумывай медицинский результат, механизм работы, диагноз, улучшение функций мозга или долгосрочный эффект.\n"
            + "\nШАБЛОН:\n"
            + template
            + "\nEVIDENCE:\n"
            + evidence_text.strip()
            + "\n"
        )

    if dk == "MO" or rf == "tip_of_day":
        age_ranges = (
            sorted(_extract_evidence_age_ranges(evidence_text))
            if rf == "tip_of_day" else []
        )
        age_guidance = (
            (
                "Для строки «👶 Возраст:» выбери ровно один возраст из EVIDENCE: "
                + "; ".join(_format_allowed_age_tuple(*age) for age in age_ranges)
                + ". Не объединяй, не сужай и не расширяй возрастные интервалы. "
                "Совет и пример должны относиться к выбранному возрасту.\n"
                if age_ranges else
                "Числовой возраст в EVIDENCE не распознан. "
                "В строке «👶 Возраст:» напиши «точный возраст в источнике не указан». "
                "Не добавляй возрастные нормы и возрастные рекомендации "
                "без прямого подтверждения в EVIDENCE.\n"
            ) if rf == "tip_of_day" else ""
        )
        template = (
            "Первая строка — H1 с одним конкретным советом на сегодня.\n"
            "Не пиши название рубрики и не пиши общую тему.\n"
            "H1 должен звучать как одно простое действие родителя дома.\n"
            "Хорошие паттерны: «Повторите последнее слово и сделайте паузу», «Дайте выбор из двух слов», «Положите игрушки в мешочек и просите называть».\n"
            "Плохие паттерны: «Развитие речи у детей», «Как помочь ребенку говорить», «Билингвизм у детей».\n\n"
            "Верни текст строго в таком скелете, без перестановки блоков и без замены названий блоков:\n\n"
            "<H1 с одним действием>\n\n"
            + (
                "👶 Возраст: точный возраст в источнике не указан\n\n"
                if rf == "tip_of_day" and not age_ranges else
                "👶 Возраст: ...\n\n"
            )
            + "<1 короткая вводная фраза>\n\n"
            "🧩 Что попробовать сегодня:\n"
            "<2–4 предложения с одним конкретным приемом>\n\n"
            "👄 Пример:\n"
            "<1–3 короткие реплики взрослого или пример мини-диалога>\n\n"
            "💡 Что это дает:\n"
            "<1 короткое предложение про один конкретный навык>\n\n"
            "Не пиши «💡 Это помогает...» вместо названия блока. Должна быть отдельная строка «💡 Что это дает:».\n"
            "После строки возраста обязательно оставь пустую строку. Перед блоками 🧩, 👄 и 💡 тоже обязательно оставь пустую строку.\n"
            "В вводной фразе не делай обзор темы и не используй канцелярит. Это должна быть живая подводка к одному домашнему шагу.\n"
            "В блоке «🧩 Что попробовать сегодня:» опиши один конкретный прием в 2–4 предложениях.\n"
            "Обязательно добавь, что говорит взрослый, что делает ребенок.\n"
            "В блоке «👄 Пример:» дай короткие реальные реплики.\n"
            "В блоке «💡 Что это дает:» назови один конкретный навык одним коротким предложением.\n\n"
            f"Источник: {source_domain}\n"
            f"🔗 {source_url}\n"
        )
        return (
            rules
            + "\nРОЛЬ:\nТы — практикующий Логопед-дефектолог и Telegram-автор, который умеет превращать статью в один прикладной совет на сегодня.\n"
            + "В Monday-рубрике нельзя делать обзор темы: только один совет, один прием, один следующий шаг для родителя.\n"
            + "\nШАБЛОН:\n"
            + template
            + ("\nВОЗРАСТ ПО EVIDENCE:\n" + age_guidance if rf == "tip_of_day" else "")
            + "\nEVIDENCE:\n"
            + evidence_text.strip()
            + "\n"
        )

    if dk == "TU" or rf in ("exercise_steps", "games_vocab"):
        template = (
            "Первая строка — короткий живой заголовок по сути игры, а не название рубрики.\n"
            "👶 Возраст: укажи диапазон\n\n"
            "Сразу начни с одного живого предложения о том, над чем сегодня играем.\n"
            "Без общих слов и без вступительной лекции.\n\n"
            "🎲 Как играть:\n"
            "Опиши одну конкретную игру или упражнение пошагово.\n"
            "Напиши, что говорит родитель, что отвечает ребенок, какой реквизит нужен.\n"
            "Добавь примеры слов и короткие реплики взрослого.\n\n"
            "💡 Что это дает: одним предложением укажи конкретный навык.\n\n"
            f"Источник: {source_domain}\n"
            f"🔗 {source_url}\n"
        )
        return (
            rules
            + "\nРОЛЬ:\nТы — практикующий Логопед-дефектолог и популярный Telegram-блогер для родителей-экспатов.\n"
            + "\nШАБЛОН:\n"
            + template
            + "\nEVIDENCE:\n"
            + evidence_text.strip()
            + "\n"
        )

    if dk == "WE" or rf == "myth_fact":
        template = (
            "Первая строка — короткий заголовок по сути мифа и практического вывода, а не название рубрики.\n"
            "👶 Возраст: укажи диапазон\n"
            "🔴 Миф: используй только утверждение, которое EVIDENCE явно называет ошибочным или прямо опровергает.\n"
            f"{MYTH_FACT_BOUNDED_INVERSION_INSTRUCTION}\n"
            "Не придумывай популярный миф из собственных знаний. Если в EVIDENCE нет явного опровергаемого утверждения — верни НЕТ_ДАННЫХ.\n\n"
            "Затем в 2–4 живых предложениях объясни, что на самом деле важно, опираясь на конкретику статьи.\n\n"
            "🧩 Что попробовать сегодня:\n"
            "Дай один практический прием или микро-упражнение без канцелярита.\n\n"
            "💡 Что это дает: одним предложением назови только то, что взрослый сможет увидеть или услышать: "
            "конкретное действие или реакцию ребенка. Не обещай развитие, улучшение речи или результат "
            "и не объясняй механизмы, которых нет в EVIDENCE.\n\n"
            f"Источник: {source_domain}\n"
            f"🔗 {source_url}\n"
        )
        return (
            rules
            + "\nРОЛЬ:\nТы — практикующий Логопед-дефектолог и Telegram-автор, который мягко развеивает мифы и сразу дает полезный следующий шаг.\n"
            + "\nШАБЛОН:\n"
            + template
            + "\nEVIDENCE:\n"
            + evidence_text.strip()
            + "\n"
        )

    if rf == "thematic_parents":
        topic_line = topic_title or "только тему, явно подтверждённую EVIDENCE"
        template = (
            "Первая строка — короткий заголовок по конкретной теме статьи.\n"
            "👶 Возраст: укажи диапазон только если он есть в EVIDENCE\n"
            f"🧭 Тема: {topic_line}\n\n"
            "🏠 Что можно попробовать дома:\n"
            "Дай 2–4 конкретных действия семьи, пронумерованных 1., 2., 3., 4. только при наличии в EVIDENCE.\n\n"
            "💡 Что это дает: одним предложением назови наблюдаемый навык без обещания результата.\n\n"
            f"Источник: {source_domain}\n"
            f"🔗 {source_url}\n"
        )
        return (
            rules
            + "\nРОЛЬ:\nТы — Логопед-дефектолог и автор спокойных практических материалов для родителей.\n"
            + "Используй только конкретные домашние действия из EVIDENCE. Не добавляй диагнозы, обещания результата, механизмы, таймеры или материалы, которых нет в источнике.\n"
            + "Не используй bilingual heading, отдельный блок о двух языках или рекомендации про русский язык, если EVIDENCE прямо не относится к двуязычию.\n"
            + "Заголовок должен естественно звучать по-русски. Предпочитай: «игра со звуком», «сказка со звуками», «слова со звуком», «как услышать звук», «игра на различение звуков». Избегай искусственных конструкций: «сказка для звуков», «упражнение для букв», «игра для речи», если можно назвать конкретный навык.\n"
            + "\nШАБЛОН:\n"
            + template
            + "\nEVIDENCE:\n"
            + evidence_text.strip()
            + "\n"
        )

    if dk == "TH" or rf == "bilingual_parents":
        template = (
            f"{rubric_title} {title_suffix}\n"
            "👶 Возраст: укажи диапазон\n\n"
            "Сразу начни с реальной ситуации семьи за границей: как звучит русский дома, где ребенок переключается между языками, что напрягает родителей.\n\n"
            "🌍 Что помогает в двуязычной семье:\n"
            "Перескажи 2–4 конкретных приема из текста человеческим языком. Никакой теории ради теории.\n\n"
            "💡 Что это дает: одним предложением объясни практический смысл.\n\n"
            f"Источник: {source_domain}\n"
            f"🔗 {source_url}\n"
        )
        return (
            rules
            + "\nРОЛЬ:\nТы — Логопед-дефектолог, который помогает семьям-экспатам поддерживать русский язык без давления и чувства вины.\n"
            + "Не представляй двуязычие, переключение языков или два языка как причину нарушений звукопроизношения, задержки речи или речевого расстройства.\n"
            + "Различай языковые особенности билингвального ребенка и возможные коммуникативные трудности. Совет должен касаться реальной практики двуязычной семьи.\n"
            + "\nШАБЛОН:\n"
            + template
            + "\nEVIDENCE:\n"
            + evidence_text.strip()
            + "\n"
        )

    if dk == "FR" or rf == "question_week":
        # Reuse the age anchors already required by the existing validator.
        allowed_ages = sorted(_extract_evidence_age_ranges(evidence_text))
        age_guidance = (
            "Для строки «👶 Возраст:» выбери один возраст из EVIDENCE: "
            + "; ".join(_format_allowed_age_tuple(*age) for age in allowed_ages)
            + ". Не объединяй, не сужай и не расширяй интервалы. "
            "Действие и наблюдение должны относиться к выбранному возрасту.\n"
            if allowed_ages else
            (
                "Числовой возраст в EVIDENCE не распознан. "
                "В строке «👶 Возраст:» напиши «точный возраст в источнике не указан». "
                "Не добавляй возрастные нормы и рекомендации для конкретного возраста "
                "без прямого подтверждения в EVIDENCE.\n"
                if rf == "question_week" else
                "Числовой возраст в EVIDENCE не распознан: не придумывай его.\n"
            )
        )
        reader_question = READER_QUESTION.get() if rf == "question_week" else ""
        question_block = (
            (
                f"❓ Вопрос недели: {reader_question}\n\n"
                "Это вопрос читателя: перенеси строку «❓ Вопрос недели:» дословно, не меняй и не дополняй его.\n"
                "Ответь на него 4–6 предложениями: сначала короткий прямой ответ, затем поясни 2–3 факта из EVIDENCE простым языком.\n"
                "Отвечай только тем, что прямо есть в EVIDENCE. Если EVIDENCE не отвечает на этот вопрос, верни НЕТ_ДАННЫХ.\n\n"
            )
            if reader_question else
            "❓ Вопрос недели: задай живой вопрос родителя по теме статьи.\n\n"
            "Ответь на него 4–6 предложениями: сначала короткий прямой ответ, затем поясни 2–3 факта из EVIDENCE простым языком.\n"
            "Если в EVIDENCE есть не упражнение, а факты, мифы, рекомендации или возрастные ориентиры — это достаточно для поста question_week.\n"
            "Не возвращай НЕТ_ДАННЫХ только потому, что в источнике нет готового упражнения.\n"
            "НЕТ_ДАННЫХ можно вернуть только если текст вообще не про детскую речь, коммуникацию, билингвизм или развитие языка.\n\n"
        )
        template = (
            "Первая строка — короткий заголовок-ответ по сути вопроса, а не название рубрики.\n"
            + (
                "👶 Возраст: точный возраст в источнике не указан\n"
                if rf == "question_week" and not allowed_ages else
                "👶 Возраст: укажи диапазон\n"
            )
            + question_block
            + "🧩 Что попробовать сегодня:\n"
            "Дай один мягкий следующий шаг для родителя: что спросить, что понаблюдать, какую ситуацию создать или какую фразу попробовать.\n\n"
            "💡 Что это дает: напиши одно завершенное предложение о конкретном навыке или наблюдении для родителя. Не оставляй этот блок пустым и не используй многоточие.\n\n"
            f"Источник: {source_domain}\n"
            f"🔗 {source_url}\n"
        )
        return (
            rules
            + "\nРОЛЬ:\nТы — Логопед-дефектолог и автор Telegram-рубрики «вопрос недели», который отвечает по-человечески, но по делу.\n"
            + "Для question_week разрешено строить полезный ответ не только из упражнений, но и из фактов, мифов, рекомендаций и возрастных ориентиров из EVIDENCE.\n"
            + "Цель: не короткая справка, а полноценный Telegram Q&A-пост примерно 350–800 символов.\n"
            + "\nШАБЛОН:\n"
            + template
            + "\nВОЗРАСТ ПО EVIDENCE:\n"
            + age_guidance
            + "\nEVIDENCE:\n"
            + evidence_text.strip()
            + "\n"
        )

    if dk == "SU" or rf == "age_norms":
        template = (
            "Первая строка — спокойный parent-friendly H1 про возрастной ориентир.\n"
            "Не пиши название рубрики, не пиши «норма речи», не пиши про нарушения, задержки, диагностику и коррекцию.\n"
            "Хорошие паттерны: «Что обычно понимает ребенок к 2 годам», «Какие фразы часто появляются ближе к 3 годам».\n\n"
            "👶 Возраст: укажи диапазон\n"
            "Ориентиры: коротко перечисли 2–4 age / milestone ориентира в одной строке.\n\n"
            "Возраст: выбери ОДИН точный числовой возраст или возрастной диапазон в месяцах или годах, который дословно есть в EVIDENCE, "
            "и перенеси его в строку «👶 Возраст:» (например «2 года» или «18–24 месяца»). "
            "Не пиши описательный возраст вроде «раннее детство» или «дошкольный возраст». "
            "Не придумывай, не сужай и не расширяй возраст.\n"
            "Весь пост — заголовок, ориентиры, текст и наблюдение дома — относится к этому же возрасту. "
            "Не смешивай ориентиры из разных возрастов EVIDENCE в одном посте.\n"
            "«Follows simple commands» / «follows simple directions» переводи как «понимает и выполняет простые просьбы "
            "или инструкции». Никогда не пиши, что ребенок «повторяет команды».\n"
            "Если заголовок обещает фразы, в ориентирах или тексте должен быть ориентир про фразы или сочетания двух слов из EVIDENCE.\n"
            "Не создавай новый пример «причина → реакция», соединяя разные утверждения EVIDENCE. "
            "Каждый пример должен сохранять ту связь, которая прямо есть в EVIDENCE.\n\n"
            "Дальше в 2–4 спокойных предложениях объясни смысл без запугивания и без патологической лексики.\n"
            "Обязательно вплети фразу: Каждый ребенок развивается индивидуально.\n"
            "Говори только про типичное развитие и наблюдаемые milestones.\n\n"
            "🏠 Что можно понаблюдать дома:\n"
            "Дай один мягкий родительский способ заметить навык в повседневной жизни или игре. Не упражнение на коррекцию, а наблюдение или естественный бытовой прием.\n\n"
            "💡 Что это дает: одним предложением объясни, что именно родитель сможет заметить.\n\n"
            f"Источник: {source_domain}\n"
            f"🔗 {source_url}\n"
        )
        return (
            rules
            + "\nРОЛЬ:\nТы — Логопед-дефектолог, который умеет говорить о возрастных ориентирах спокойно, точно и без нагнетания.\n"
            + "В Sunday-рубрике запрещены патологические, коррекционные и диагностические акценты.\n"
            + "\nШАБЛОН:\n"
            + template
            + "\nEVIDENCE:\n"
            + evidence_text.strip()
            + "\n"
        )

    template = (
        "Первая строка — короткий живой заголовок по сути поста, а не название рубрики.\n"
        "👶 Возраст: укажи диапазон\n\n"
        "Сразу начни с сути: над чем сегодня работаем или что можно заметить у ребенка по теме статьи.\n\n"
        "🧩 Что попробовать сегодня:\n"
        "Дай один конкретный прием, сценарий общения или микро-упражнение из текста.\n\n"
        "💡 Что это дает: одним предложением назови конкретный навык.\n\n"
        f"Источник: {source_domain}\n"
        f"🔗 {source_url}\n"
    )

    footer = ""
    if disclaimer:
        footer += f"\nℹ️ {norm_space(disclaimer)}\n"

    return (
        rules
        + "\nРОЛЬ:\nТы — практикующий Логопед-дефектолог и Telegram-автор, который объясняет коротко, тепло и с конкретной пользой.\n"
        + "\nШАБЛОН:\n"
        + template
        + "\nEVIDENCE:\n"
        + evidence_text.strip()
        + "\n"
        + footer
    )


def build_generation_prompt(
    day_key: str,
    rubric_title: str,
    rubric_format: str,
    audience: str,
    title_suffix: str,
    source_domain: str,
    source_url: str,
    evidence_text: str,
    disclaimer: str,
    hashtags: List[str],
    max_chars: int,
    evidence_prevalidated: bool = False,
    topic_id: str = "",
    topic_title: str = "",
) -> str:
    raw_prompt = _build_generation_prompt_raw(
        day_key=day_key,
        rubric_title=rubric_title,
        rubric_format=rubric_format,
        audience=audience,
        title_suffix=title_suffix,
        source_domain=source_domain,
        source_url=source_url,
        evidence_text=evidence_text,
        disclaimer=disclaimer,
        hashtags=hashtags,
        max_chars=max_chars,
        evidence_prevalidated=evidence_prevalidated,
        topic_id=topic_id,
        topic_title=topic_title,
    )
    return _prepare_generation_prompt(
        raw_prompt,
        evidence_text,
        is_pro_format=(audience or "parents").strip().lower() == "pros"
        or (rubric_format or "").strip().lower() == "pro_friendly",
        evidence_prevalidated=evidence_prevalidated,
    )


# -----------------------
# Image prompt helpers
# -----------------------

def _clean_image_prompt(text: str) -> str:
    s = (text or "").strip().replace("\r\n", "\n")
    s = re.sub(r"^```[a-zA-Z]*\n", "", s)
    s = re.sub(r"\n```$", "", s)
    s = s.replace("\n", " ")
    s = re.sub(r"^(prompt|image prompt)\s*:\s*", "", s, flags=re.IGNORECASE)
    s = s.strip(" \"'“”")
    return norm_space(s)


def _validate_image_prompt(prompt: str, body_text: str = "", rubric_id: str = "") -> Tuple[bool, str]:
    p = _clean_image_prompt(prompt)
    if not p:
        return False, "empty"
    if len(p) < 12:
        return False, "too_short"
    if len(p) > 900:
        return False, "too_long"
    if re.search(r"[А-Яа-яЁё]", p):
        return False, "non_english"
    if any(marker in p for marker in ["EVIDENCE", "ШАБЛОН", "#пример_тега"]):
        return False, "template_leak"

    prompt_blob = _normalize_scan_text(p)
    body_blob = _normalize_scan_text(body_text)

    seasonal_or_elderly_context = bool(
        re.search(r"(новогод|рождеств|праздник|санта|дед мороз|пожил|бабуш|дедуш|elderly|grandparent|holiday|christmas|santa)", body_blob)
    )
    if re.search(r"\b(santa|father christmas|christmas|holiday|elderly (?:man|woman))\b", prompt_blob) and not seasonal_or_elderly_context:
        return False, "visual_prompt_topic_mismatch"

    listening_context = bool(re.search(r"(слуш|аудио|звук|фонемат|наушник|headphones?|headset|listen|audio|sound)", body_blob))
    if re.search(r"\b(headphones?|headset)\b", prompt_blob) and not listening_context:
        return False, "visual_prompt_topic_mismatch"

    letter_context = bool(
        re.search(r"(букв|чтен|читать|прочит|звукобукв|звук\s*[-—]\s*букв|letter|reading|sound-letter)", body_blob)
    )
    random_letters = re.search(r"\b(random|floating|scattered)\s+(?:letters?|numbers?|alphabet|abc)\b", prompt_blob)
    letter_props = re.search(r"\b(letter|alphabet|abc)\s+(?:cards?|blocks?|tiles?)\b", prompt_blob)
    if (random_letters or letter_props) and not letter_context:
        return False, "visual_prompt_topic_mismatch"
    if "Action:" not in p and "; allowed props:" not in p:
        return True, "ok"
    return _validate_compiled_visual_prompt(
        p,
        rubric_id,
        allowed_props=_mentioned_visual_props(body_text),
    )


def _mentioned_visual_props(body_text: str) -> List[str]:
    blob = _sanitize_visual_post_body(body_text).lower().replace("ё", "е")
    candidates: List[Tuple[int, str]] = []

    def add(label: str, *patterns: str) -> None:
        positions = [match.start() for pattern in patterns if (match := re.search(pattern, blob, flags=re.IGNORECASE))]
        if positions:
            candidates.append((min(positions), label))

    has_cards = bool(re.search(r"\b(?:карточ\w*|picture\s+cards?)\b", blob))
    add("book", r"\bкниг\w*\b", r"\bкниж\w*\b", r"\bbooks?\b")
    if has_cards:
        add("picture cards", r"\bкарточ\w*\b", r"\bpicture\s+cards?\b")
    else:
        add("picture", r"\bкартинк\w*\b", r"\bизображени\w*\b", r"\bpictures?\b")
    add("toy car", r"\bмашинк\w*\b", r"\btoy\s+cars?\b")
    if re.search(r"\bигруш\w*\b(?!\s+машин\w*)|\btoys?\b(?!\s+cars?\b)", blob):
        add("toy", r"\bигруш\w*\b", r"\btoys?\b")
    add("ball", r"\bмяч\w*\b", r"\bballs?\b")
    add("mirror", r"\bзеркал\w*\b", r"\bmirrors?\b")
    add("tablet", r"\bпланшет\w*\b", r"\btablets?\b")
    add("computer", r"\bкомпьютер\w*\b", r"\bcomputers?\b")
    add("headphones", r"\bнаушник\w*\b", r"\bheadphones?\b")
    add("notebook", r"\bблокнот\w*\b", r"\bтетрад\w*\b", r"\bnotebooks?\b")
    add("cup", r"\bчашк\w*\b", r"\bстакан\w*\b", r"\bcups?\b")
    add("water", r"\bвод(?:а|ы|е|у|ой|ою)\b", r"\bwater\b")
    add("drum", r"\bбарабан\w*\b", r"\bdrums?\b")
    add("tambourine", r"\bбубен\w*\b", r"\btambourines?\b")
    add("metronome", r"\bметроном\w*\b", r"\bmetronomes?\b")
    add("light indicator", r"\bсветов\w*\s+индикатор\w*\b", r"\blight\s+indicators?\b")
    add("pencil", r"\bкарандаш\w*\b", r"\bpencils?\b")
    add("paper", r"\bбумаг\w*\b", r"\bлист(?:ок|а|ы|е|у|ом)?\b", r"\bpaper\b")
    add("blocks", r"\bкубик\w*\b", r"\bблок\w*\b", r"\bblocks?\b")
    add("puzzle", r"\bпазл\w*\b", r"\bpuzzles?\b")

    props: List[str] = []
    for _, label in sorted(candidates, key=lambda item: item[0]):
        if label not in props:
            props.append(label)
        if len(props) == 3:
            break
    return props


def _sanitize_visual_post_body(body_text: str) -> str:
    lines = (body_text or "").replace("\r\n", "\n").split("\n")
    kept: List[str] = []
    skip_benefit = False
    action_heading = re.compile(r"^(?:как играть|как провести|что попробовать|ход игры|упражнение)\b", re.IGNORECASE)
    benefit_heading = re.compile(r"^(?:польза|почему это полезно|зачем это нужно)\b", re.IGNORECASE)
    for raw_line in lines:
        line = norm_space(raw_line)
        if not line or line.startswith("#"):
            continue
        lower = line.lower()
        if lower.startswith(("источник:", "source:", "ссылка:", "url:")) or "http://" in lower or "https://" in lower:
            continue
        heading_text = re.sub(r"^[^\wА-Яа-яЁё]+", "", line).strip()
        if benefit_heading.match(heading_text):
            skip_benefit = True
            continue
        if action_heading.match(heading_text):
            skip_benefit = False
        if skip_benefit:
            continue
        kept.append(line)
        if len(kept) >= 16:
            break
    return "\n".join(kept)[:1800]


def _extract_visual_age_descriptor(body_text: str) -> str:
    text = (body_text or "").lower().replace("ё", "е")
    month_range = re.search(r"(\d{1,2})\s*[-–—]\s*(\d{1,2})\s*(?:мес\.?|месяц\w*)", text)
    if month_range:
        low, high = int(month_range.group(1)), int(month_range.group(2))
        midpoint = (low + high) / 2
        if high < 36:
            years = max(1, min(2, round(midpoint / 12)))
            return f"{years}-year-old toddler"
        return "toddler"

    month = re.search(r"(\d{1,2})\s*(?:мес\.?|месяц\w*)", text)
    if month and int(month.group(1)) < 36:
        years = max(1, min(2, round(int(month.group(1)) / 12)))
        return f"{years}-year-old toddler"
    if re.search(r"до\s*3\s*(?:лет|года)", text):
        return "toddler"

    year_range = re.search(r"(\d{1,2})\s*[-–—]\s*(\d{1,2})\s*(?:лет|года|год)", text)
    if year_range:
        low, high = int(year_range.group(1)), int(year_range.group(2))
        if high < 3:
            return "toddler"
        if low >= 7:
            return "school-age child"
        return "preschool child"

    year = re.search(r"(\d{1,2})\s*(?:лет|года|год)\b", text)
    if year:
        value = int(year.group(1))
        if value < 3:
            return "toddler"
        if value < 7:
            return "preschool child"
        return "school-age child"
    return "young child"


def _extract_first_visual_step(body_text: str) -> str:
    lines = _sanitize_visual_post_body(body_text).split("\n")
    headings = re.compile(r"^(?:как играть|как провести|что попробовать|ход игры|упражнение)\b", re.IGNORECASE)
    action_words = re.compile(
        r"\b(?:покаж\w*|предлож\w*|попрос\w*|полож\w*|возьм\w*|назов\w*|повтор\w*|"
        r"удар\w*|хлоп\w*|выбер\w*|соедин\w*|укаж\w*|постав\w*|произнес\w*|прочит\w*|кат\w*)\b",
        re.IGNORECASE,
    )
    for index, raw_line in enumerate(lines):
        line = re.sub(r"^[^\wА-Яа-яЁё]+", "", raw_line).strip()
        if headings.match(line):
            inline = line.split(":", 1)[1].strip() if ":" in line else ""
            if inline:
                return inline
            for candidate in lines[index + 1:index + 4]:
                candidate = re.sub(r"^\s*(?:\d+[.)]|[-•–—])\s*", "", candidate).strip()
                if candidate:
                    return candidate
    for raw_line in lines:
        if action_words.search(raw_line):
            return re.sub(r"^\s*(?:\d+[.)]|[-•–—])\s*", "", raw_line).strip()
    return lines[0] if lines else ""


def _action_requires_adult(action: str, body_text: str) -> bool:
    text = f"{action} {_extract_first_visual_step(body_text)}".lower().replace("ё", "е")
    return bool(
        re.search(
            r"\b(?:parent|adult|specialist|therapist|родител\w*|взросл\w*|специалист\w*|"
            r"покаж\w*|предлож\w*|попрос\w*|дает|дайте|моделир\w*)\b",
            text,
        )
    )


def _visual_actor_terms(rubric_id: str) -> tuple[str, str]:
    rubric = (rubric_id or "").strip().lower()
    if rubric in PARENT_VISUAL_RUBRICS:
        return "the parent", "the child"
    if rubric == "method_piggybank":
        return "the speech specialist", "the child"
    if rubric == "age_norms":
        return "the child", "the child"
    return "the adult", "the child"


def _deterministic_visual_action(body_text: str, rubric_id: str, props: List[str]) -> str:
    text = f"{_extract_first_visual_step(body_text)} {body_text}".lower().replace("ё", "е")
    actor, child = _visual_actor_terms(rubric_id)
    single_child = actor == child
    prop_set = set(props)
    if "вежлив" in text and "просьб" in text:
        request_targets: List[str] = []
        if "toy" in prop_set:
            request_targets.append("a toy")
        if {"cup", "water"}.issubset(prop_set):
            request_targets.append("a cup of water")
        elif "cup" in prop_set:
            request_targets.append("a cup")
        elif "water" in prop_set:
            request_targets.append("water")
        target = " beside ".join(request_targets)
        if single_child:
            if target:
                return f"the child makes a polite request while pointing to {target} and waits for a response"
            return "the child makes a polite request and waits for a response"
        if target:
            return f"{actor} models a polite request while {child} points to {target} and repeats the request"
        return f"{actor} models a polite request while {child} repeats the request and waits for a response"
    if "drum" in prop_set and "metronome" in prop_set:
        if single_child:
            return "the child taps a drum in time with a metronome and follows the rhythm"
        return f"{actor} taps a drum in time with a metronome while {child} copies the rhythm"
    if "drum" in prop_set:
        if single_child:
            return "the child taps a drum and follows the rhythm"
        return f"{actor} taps a drum while {child} copies the rhythm"
    if "tambourine" in prop_set:
        if single_child:
            return "the child taps a tambourine and follows the rhythm"
        return f"{actor} taps a tambourine while {child} copies the rhythm"
    if "picture cards" in prop_set:
        if single_child:
            return "the child selects and names one picture card"
        return f"{actor} shows one picture card while {child} points to and names the card"
    if "toy car" in prop_set:
        if single_child:
            return "the child rolls a toy car and names the action"
        return f"{actor} rolls a toy car while {child} names the action"
    if "ball" in prop_set:
        if single_child:
            return "the child rolls a ball and repeats one target word"
        return f"{actor} rolls a ball while {child} repeats one target word"
    if "mirror" in prop_set:
        if single_child:
            return "the child copies one visible speech movement while looking in a mirror"
        return f"{actor} demonstrates one speech movement while {child} copies it in a mirror"
    if "book" in prop_set:
        if single_child:
            return "the child points to one page in a book and names what is shown"
        return f"{actor} points to one page in a book while {child} names what is shown"
    if single_child:
        return "the child performs the first clearly described developmental action"
    return f"{actor} demonstrates the first described activity while {child} responds"


def _parse_visual_brief_json(raw: str) -> Tuple[Dict[str, object] | None, str]:
    text = (raw or "").strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None, "invalid_json"
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, "invalid_json"
    if not isinstance(payload, dict):
        return None, "invalid_json"
    action = norm_space(str(payload.get("action", "")))
    setting = norm_space(str(payload.get("setting", "")))
    props = payload.get("props", [])
    if len(action) < 8 or re.search(r"[А-Яа-яЁё]", action):
        return None, "invalid_action"
    if not setting or re.search(r"[А-Яа-яЁё]", setting):
        return None, "invalid_setting"
    if not isinstance(props, list) or any(not isinstance(prop, str) for prop in props):
        return None, "invalid_props"
    return {"action": action, "setting": setting, "props": props}, "ok"


def _normalize_visual_setting(setting: str, rubric_id: str) -> str:
    rubric = (rubric_id or "").strip().lower()
    if rubric == "method_piggybank":
        return "simple uncluttered speech therapy room"
    value = norm_space(setting).lower()
    if any(token in value for token in ("home", "living room", "play area", "table")):
        return "simple uncluttered home play area"
    return "simple uncluttered play area"


# The adult is asked to sing: a verb, never the noun alone, because "включите
# песенку" means playing a recording. Negation is decided by _step_asks_to_sing.
SINGING_STEP_RE = re.compile(
    r"\b(?:спойте|пойте|попойте|напевайте|напойте|пропойте|подпевайте|"
    r"подпойте|спеть|петь|попеть|споем(?:те)?|попоем(?:те)?|поем вместе)\b"
)
# Negation belongs to the singing verb, not to an earlier or later action.
# In particular "вместо записи спойте" is positive, whereas
# "вместо того чтобы петь" is negative.
SINGING_NEGATION_BEFORE_RE = re.compile(
    r"(?:\bне\s+|\bне\s+(?:надо|нужно|следует|стоит|обязательно|рекомендуется)"
    r"(?:\s+\w+){0,3}\s+|\bнельзя(?:\s+\w+){0,2}\s+|"
    r"\bне\s+(?:пытайтесь|начинайте|просите)(?:\s+\w+){0,2}\s+|"
    r"\bвместо\s+того\s+чтобы\s+)$"
)
SINGING_CLAUSE_SPLIT_RE = re.compile(r"[.;:!?()]|\s[—–-]\s")
SINGING_TRAILING_NEGATION_FILLERS = frozenset({
    "сегодня", "сейчас", "пожалуй", "все", "же", "совсем", "вовсе", "больше", "пока",
    "теперь", "вообще", "наверное", "вероятно", "вовсе", "тоже",
})
# "Петь — не надо": the clause split separates the infinitive from its own
# modal. An infinitive after the modal ("— не нужно стесняться") governs
# something else and leaves singing affirmative.
SINGING_DASH_NEGATION_RE = re.compile(
    r"^\s[—–-]\s+(?:(?:" + "|".join(sorted(SINGING_TRAILING_NEGATION_FILLERS)) + r")[\s,]+)*"
    r"не\s+(?:нужно|надо|следует|стоит)\b(?!\s+[а-я]+(?:ть|ться|ти|тись)\b)"
)
# An explicit volume/tempo/duration limit is not a ban on singing itself.
# Keep this intentionally narrow; unknown following words stay under the
# existing fail-closed prohibition rule, including dates and "и не".
SINGING_DASH_MANNER_LIMIT_RE = re.compile(
    r"^\s+(?:(?:очень|слишком|чересчур|так|настолько)\s+)*"
    r"(?:громко|долго|идеально|быстро|резко|тихо|медленно|подолгу)\b"
)
EQUAL_PLAYBACK_ALTERNATIVE_RE = re.compile(
    r"\b(?:включ\w*|постав\w*|запуст\w*|проигра\w*)\b.{0,65}"
    r"\b(?:музык\w*|мелоди\w*|запис\w*|песн\w*|песенк\w*|аудио\w*)\b"
)
# Playback devices are the alternative to singing, never its subject.
AUDIO_DEVICE_VISUAL_PROPS = frozenset({"tablet", "computer", "headphones"})
# Audio playback in the structured visual brief, in its action or its props.
AUDIO_PLAYBACK_ACTION_RE = re.compile(
    r"\b(?:press(?:es|ing)? play|music player|audio player|speakers?|radio|"
    r"(?:play|turn)(?:s|ing)?(?: on)? (?:music|a song|a melody|a recording|the radio|a speaker))\b",
    re.IGNORECASE,
)
AUDIO_PLAYBACK_PROP_RE = re.compile(
    r"\b(?:music player|audio player|speakers?|radio|phone|tablet|recording)\b",
    re.IGNORECASE,
)
SINGING_VISUAL_ACTION = (
    "the parent sings a short song to the child while the child listens and responds with a smile or gesture"
)


def _primary_exercise_step(body_text: str) -> str:
    """The exercise's first concrete step, the step the visual brief depicts.

    Under an action heading this is the heading's step; without one, the first
    numbered step, so an age or intro line is never mistaken for the exercise.
    """
    lines = _sanitize_visual_post_body(body_text).split("\n")
    headings = re.compile(r"^(?:как играть|как провести|что попробовать|ход игры|упражнение)\b", re.IGNORECASE)
    if not any(headings.match(re.sub(r"^[^\wА-Яа-яЁё]+", "", line).strip()) for line in lines):
        for line in lines:
            numbered = re.match(r"^\s*\d+[.)]\s*(.+)$", line)
            if numbered:
                return numbered.group(1).strip()
    return _extract_first_visual_step(body_text)


def _step_asks_to_sing(step: str) -> bool:
    """Detect a non-negated singing instruction, without treating a noun as a verb."""
    text = (step or "").lower().replace("ё", "е")
    clause_ends = [separator.start() for separator in SINGING_CLAUSE_SPLIT_RE.finditer(text)] + [len(text)]
    for clause, clause_end in zip(SINGING_CLAUSE_SPLIT_RE.split(text), clause_ends):
        for match in SINGING_STEP_RE.finditer(clause):
            prefix = clause[:match.start()]
            if SINGING_NEGATION_BEFORE_RE.search(prefix):
                continue
            # For infinitives, a nearby trailing "не нужно" can negate singing:
            # "Петь сегодня, пожалуй, не нужно". Do not let "не нужно"
            # in a separate activity negate an imperative such as "Спойте".
            verb = match.group(0)
            if verb in ("петь", "спеть", "попеть"):
                after = re.findall(r"[a-zа-я]+", clause[match.end():])
                dash_tail = text[clause_end:]
                dash_negation = SINGING_DASH_NEGATION_RE.match(dash_tail)
                if (all(word in SINGING_TRAILING_NEGATION_FILLERS for word in after)
                        and dash_negation
                        and not SINGING_DASH_MANNER_LIMIT_RE.match(dash_tail[dash_negation.end():])):
                    continue
                for pos in range(min(6, len(after)-1)):
                    if after[pos:pos+2] in (["не", "нужно"], ["не", "надо"],
                                            ["не", "следует"], ["не", "стоит"]):
                        if all(word in SINGING_TRAILING_NEGATION_FILLERS for word in after[:pos]):
                            break
                else:
                    return True
                continue
            return True
    return False


def _step_offers_equal_audio_alternative(step: str) -> bool:
    """'Play a melody OR sing' permits either truthful visual; neither is forced."""
    text = (step or "").lower().replace("ё", "е")
    choices = re.split(r"\bили\b", text)
    for left, right in zip(choices, choices[1:]):
        if (_step_asks_to_sing(left) and EQUAL_PLAYBACK_ALTERNATIVE_RE.search(right)
                or _step_asks_to_sing(right) and EQUAL_PLAYBACK_ALTERNATIVE_RE.search(left)):
            return True
    return False


def _primary_step_asks_parent_to_sing(body_text: str, rubric_id: str) -> bool:
    if (rubric_id or "").strip().lower() != "play_and_speak":
        return False
    step = _primary_exercise_step(body_text)
    return _step_asks_to_sing(step) and not _step_offers_equal_audio_alternative(step)


def _align_singing_visual_brief(
    payload: Dict[str, object], *, body_text: str, rubric_id: str
) -> Dict[str, object]:
    """Align a playback brief only with a required, nonoptional singing step.

    Two equally offered choices ("включите мелодию или спойте") are both
    grounded in the instruction, so preserve either action. The #528-shaped
    caption is an unverified fixture, not evidence of a published instruction.
    Roles, age, and other visual safeguards remain unchanged.
    """
    if not _primary_step_asks_parent_to_sing(body_text, rubric_id):
        return payload
    action = norm_space(str(payload.get("action", "")))
    raw_props = payload.get("props")
    props = [norm_space(str(prop)) for prop in raw_props] if isinstance(raw_props, list) else []
    if not (
        AUDIO_PLAYBACK_ACTION_RE.search(action)
        or any(AUDIO_PLAYBACK_PROP_RE.search(prop) for prop in props)
    ):
        return payload
    return {**payload, "action": SINGING_VISUAL_ACTION, "props": []}


def _compile_image_prompt_from_payload(
    payload: Dict[str, object],
    *,
    body_text: str,
    audience: str,
    rubric_id: str,
) -> Tuple[str, VisualBrief | None, str]:
    del audience
    action = norm_space(str(payload.get("action", "")))
    if len(action) < 8 or re.search(r"[А-Яа-яЁё]", action):
        return "", None, "invalid_action"

    allowed_props = _mentioned_visual_props(body_text)
    requested_props = payload.get("props", [])
    selected_props: List[str] = []
    if isinstance(requested_props, list):
        for raw_prop in requested_props:
            value = norm_space(str(raw_prop)).lower()
            for allowed in allowed_props:
                if allowed == value or allowed in value or value in allowed:
                    if allowed not in selected_props:
                        selected_props.append(allowed)
            if len(selected_props) >= 3:
                break

    rubric = (rubric_id or "").strip().lower()
    age_descriptor = _extract_visual_age_descriptor(body_text)
    adult_required = rubric == "age_norms" and _action_requires_adult(action, body_text)
    brief = VisualBrief(
        rubric_id=rubric,
        role_rule=build_visual_role_rule(
            rubric,
            age_descriptor=age_descriptor,
            adult_required=adult_required,
        ),
        age_descriptor=age_descriptor,
        setting=_normalize_visual_setting(str(payload.get("setting", "")), rubric),
        action=action,
        props=tuple(selected_props[:3]),
    )
    prompt = _compile_visual_prompt(brief)
    ok, reason = _validate_image_prompt(prompt, body_text=body_text, rubric_id=rubric)
    if not ok:
        return "", None, reason
    return prompt, brief, "ok"


def _deterministic_visual_prompt(body_text: str, audience: str, rubric_id: str) -> str:
    props = _mentioned_visual_props(body_text)
    action = _deterministic_visual_action(body_text, rubric_id, props)
    # The provider-free path enforces required singing, but never overrides
    # equal playback/singing alternatives; instrument steps retain their props.
    if _primary_step_asks_parent_to_sing(body_text, rubric_id) and not (
        set(_mentioned_visual_props(_primary_exercise_step(body_text))) - AUDIO_DEVICE_VISUAL_PROPS
    ):
        action, props = SINGING_VISUAL_ACTION, []
    payload: Dict[str, object] = {
        "action": action,
        "setting": (
            "simple speech therapy room"
            if (rubric_id or "").strip().lower() == "method_piggybank"
            else "simple home play area"
        ),
        "props": props,
    }
    prompt, _, _ = _compile_image_prompt_from_payload(
        payload,
        body_text=body_text,
        audience=audience,
        rubric_id=rubric_id,
    )
    return prompt


def build_image_prompt_prompt(
    title: str,
    body_text: str,
    audience: str,
    rubric_id: str = "",
) -> str:
    safe_title = norm_space(title)
    safe_body = _sanitize_visual_post_body(body_text)
    rubric = (rubric_id or "").strip().lower()
    age_descriptor = _extract_visual_age_descriptor(safe_body)
    role_rule = build_visual_role_rule(rubric, age_descriptor=age_descriptor)
    props = _mentioned_visual_props(safe_body)
    first_step = _extract_first_visual_step(safe_body)
    prop_rule = ", ".join(props) if props else "none"

    return (
        "Extract one visually distinct action from this educational post. Return JSON only, with exactly these keys:\n"
        '{"action":"one visible action in English","setting":"one simple setting in English","props":["explicit prop"]}\n'
        "The action must describe one observable interaction from the first concrete step. "
        "When the first concrete step requires the adult to sing, illustrate the adult singing to the child rather than unrelated playback. "
        "For an explicit equal choice (play a melody OR sing), either supported action is valid. "
        "Do not write an image prompt. Do not choose the number, roles, ages, art style, camera, or negative constraints.\n"
        "Use only props from Allowed props; return at most three. Do not infer typical therapy equipment. "
        "Never include probes, spatulas, tongue depressors, spoons used intraorally, or other oral tools.\n"
        f"Audience: {audience or 'parents'}\n"
        f"Rubric: {rubric or 'unknown'}\n"
        f"Code-defined roles (context only, do not repeat): {role_rule}\n"
        f"Detected age: {age_descriptor}\n"
        f"Allowed props: {prop_rule}\n"
        f"First concrete step: {first_step or 'not found'}\n"
        f"Title: {safe_title}\n"
        f"Post facts:\n{safe_body}\n"
    )


# Only fixed validator reason codes are eligible for logs. Never emit raw model
# responses, post text, exception strings or unexpected validator messages.
_VISUAL_BRIEF_LOG_REASONS = frozenset({
    "invalid_json", "invalid_action", "invalid_setting", "invalid_props",
    "empty", "too_short", "too_long", "non_english", "template_leak",
    "visual_prompt_topic_mismatch", "invalid_visual_brief", "role_rule_not_first",
    "missing_action", "invalid_parent_roles", "invalid_parent_child_descriptor",
    "invalid_method_roles", "invalid_age_norm_roles", "contradictory_roles",
    "action_role_mismatch", "visual_text_instruction", "risky_oral_tool",
    "too_many_props", "action_unsupported_visual_prop", "unsupported_visual_prop",
})


def _visual_brief_log_reason(reason: object) -> str:
    if isinstance(reason, str) and reason in _VISUAL_BRIEF_LOG_REASONS:
        return reason
    return "unclassified"


async def generate_image_prompt_async(
    title: str,
    body_text: str,
    audience: str,
    provider: str,
    groq_key: str,
    gemini_key: str,
    rubric_id: str = "",
) -> Tuple[str, bool, str]:
    prov = (provider or "auto").strip().lower()
    prompt = build_image_prompt_prompt(title=title, body_text=body_text, audience=audience, rubric_id=rubric_id)

    async def _compile_raw(raw: str) -> Tuple[str, bool, str]:
        payload, parse_reason = _parse_visual_brief_json(raw)
        if payload is None:
            return "", False, parse_reason
        payload = _align_singing_visual_brief(
            payload, body_text=body_text, rubric_id=rubric_id
        )
        compiled, _, compile_reason = _compile_image_prompt_from_payload(
            payload,
            body_text=body_text,
            audience=audience,
            rubric_id=rubric_id,
        )
        return compiled, bool(compiled), compile_reason

    async def _try_with_repair(
        generate: Callable[[str], object],
        provider_name: str,
    ) -> Tuple[str, bool, str]:
        raw = await generate(prompt)  # type: ignore[misc]
        compiled, ok, reason = await _compile_raw(str(raw))
        if ok:
            return compiled, True, f"ok:{provider_name}"
        print(
            f"[VISUAL_BRIEF_REJECT] provider={provider_name} stage=initial "
            f"reason={_visual_brief_log_reason(reason)}",
            flush=True,
        )

        repair_hint = {
            "action_role_mismatch": "Use only the actor named in Code-defined roles.",
            "action_unsupported_visual_prop": "Remove every object from action unless it is listed in Allowed props and props.",
        }.get(reason, "")
        repair_prompt = (
            f"{prompt}\nThe previous response was invalid ({reason}). "
            f"{repair_hint} Repair it once. Return only valid JSON with action, setting, and props."
        )
        repaired_raw = await generate(repair_prompt)  # type: ignore[misc]
        repaired, repaired_ok, repaired_reason = await _compile_raw(str(repaired_raw))
        if repaired_ok:
            return repaired, True, f"ok:{provider_name}_retry"
        print(
            f"[VISUAL_BRIEF_REJECT] provider={provider_name} stage=repair "
            f"reason={_visual_brief_log_reason(repaired_reason)}",
            flush=True,
        )
        return "", False, f"invalid_{provider_name}_image_brief:{repaired_reason}"

    async def _try_groq() -> Tuple[str, bool, str]:
        if not groq_key:
            return "", False, "GROQ_API_KEY_missing"

        async def generate(value: str) -> str:
            return await groq_chat(value, groq_key)

        return await _try_with_repair(generate, "groq")

    async def _try_gemini() -> Tuple[str, bool, str]:
        if not gemini_key:
            return "", False, "GEMINI_API_KEY_missing"

        async def generate(value: str) -> str:
            return await gemini_generate(value, gemini_key)

        return await _try_with_repair(generate, "gemini")

    def fallback(note: str) -> Tuple[str, bool, str]:
        compiled = _deterministic_visual_prompt(body_text, audience, rubric_id)
        if compiled:
            return compiled, True, f"ok:deterministic_fallback:{note}"
        return "", False, f"image_prompt_failed:{note}"

    if prov == "none":
        return "", False, "provider:none"

    groq_err = ""
    if prov in ("auto", "groq"):
        try:
            result = await _try_groq()
            if result[1]:
                return result
            groq_err = result[2]
            if prov == "groq":
                return fallback(groq_err)
        except Exception as e:
            groq_err = str(e)
            if prov == "groq":
                return fallback(f"groq_image_prompt_failed:{groq_err}")

    if prov in ("auto", "gemini"):
        try:
            result = await _try_gemini()
            if result[1]:
                return result
            return fallback(f"{result[2]}|groq={groq_err}")
        except Exception as e:
            if "gemini_quota_exhausted_cached" in str(e):
                return fallback("gemini_quota_exhausted_cached")
            if "gemini_quota_exhausted" in str(e):
                return fallback("gemini_quota_exhausted")
            return fallback(f"gemini_image_prompt_failed:{e}|groq={groq_err}")

    return fallback(f"groq={groq_err}")


PRO_FRIENDLY_REPAIR_EXACT_REASONS = {
    "no_data_in_source",
    "empty",
    "too_short",
    "template_leak",
    "pro_empty",
    "pro_title_too_long",
    "pro_markdown_or_template_leak",
    "pro_generic_benefit",
    "pro_missing_goal",
    "pro_missing_materials",
    "pro_missing_steps",
    "pro_missing_observation_criterion",
    "pro_missing_method_card_heading",
    "pro_unsupported_observation_claim",
    "pro_too_abstract",
    "pro_old_academic_structure",
    "pro_risky_manual_technique",
}

PRO_FRIENDLY_REPAIR_PREFIX_REASONS = (
    "banned_phrase",
    "unsupported_mechanism_claim",
    "pro_unsupported_concrete_detail",
    "pro_unsupported_numeric_detail",
)


def _should_repair_pro_friendly_reason(reason: str) -> bool:
    reason = (reason or "").strip()
    return reason in PRO_FRIENDLY_REPAIR_EXACT_REASONS or any(
        reason.startswith(prefix + ":") for prefix in PRO_FRIENDLY_REPAIR_PREFIX_REASONS
    )


def build_pro_friendly_repair_prompt(
    base_prompt: str,
    reason: str,
    evidence_prevalidated: bool = False,
    topic_id: str = "",
    topic_title: str = "",
) -> str:
    reason = (reason or "").strip()
    if not _should_repair_pro_friendly_reason(reason):
        return ""

    if evidence_prevalidated:
        safe_base_prompt = _remove_general_no_data_rules_for_prevalidated_evidence(base_prompt or "")
        return (
            safe_base_prompt
            + _topic_instruction(topic_id, topic_title)
            + "\n\nREPAIR: Evidence already passed pre-validation.\n"
            + f"Validation reason: {reason}.\n"
            + "Select one concrete action and one explicitly named exercise or material from the evidence anchors and evidence.\n"
            + "Return a practical pro_friendly method card with exactly three short numbered steps.\n"
            + "Use exact section headers, in order: 👩‍⚕️ Аудитория: специалисты; 🎯 Цель:; 🧰 Материалы:; "
              "🔁 Как провести:; ✅ На что смотреть:; 💡 Вариант усложнения:.\n"
            + "Start with a short, concrete method title; under 🔁 Как провести: provide exactly "
              "three numbered steps (1., 2., 3.) using only specialist and child actions grounded in EVIDENCE; do not invent response recording.\n"
            + "For ✅ На что смотреть: report only the immediate observable child response inherent in "
              "the evidence-backed task, never improvement, diagnosis, or promised therapeutic outcome.\n"
            + "If the evidence has no grounded progression, use a simple variation only when "
              "explicitly supported by the evidence; never invent new objects or task levels.\n"
            + "Do not add timers, repetition counts, new objects, progression stages, medical promises, or unsupported observations.\n"
            + "Use only a safe alternative when the evidence contains a risky manual or intraoral action."
        )

    no_data_note = ""
    if reason == "no_data_in_source":
        no_data_note = (
            "Pre-LLM evidence gate уже нашёл в источнике действие и упражнение/материал. "
            "Не возвращай НЕТ_ДАННЫХ автоматически: построй карточку только из этих найденных действий и материалов, "
            "не добавляя новых деталей. "
        )

    return (
        base_prompt
        + _topic_instruction(topic_id, topic_title)
        + "\n\nПОВТОРИ pro_friendly method card. Предыдущий вариант не прошёл строгую валидацию.\n"
        + f"Точная причина валидации: {reason}\n"
        + no_data_note
        + "Верни структурированный Telegram-пост: H1 до 90 символов, затем 👩‍⚕️ Аудитория: специалисты, "
        + "затем блоки 🎯 Цель:, 🧰 Материалы:, 🔁 Как провести: с ровно тремя короткими шагами 1., 2., 3., "
        + "✅ На что смотреть:, 💡 Вариант усложнения:. "
        + "Это должна быть практическая карточка метода, а не академический конспект. "
        + "Не используй Введение, Главные выводы, Практическое применение, Суть или Выводы. "
        + "В шагах должны быть конкретные действия специалиста и ребёнка. "
        + "В ✅ На что смотреть: пиши только непосредственную наблюдаемую реакцию ребёнка из задания. "
        + "Не придумывай медицинский результат, механизм работы, диагноз, улучшение функций мозга или долгосрочный эффект. "
        + "Не повторяй рискованные ручные или внутриротовые действия: ввод зонда, шпателя, ложки или другого предмета в рот ребёнка, тяни, дави или смещай язык, самостоятельный массаж языка, нёба или дёсен. "
        + "Строй карточку только из EVIDENCE; не придумывай таймеры, зеркало, карточки, картинки, уровни, режимы, "
        + "программы, количество повторов или этапы прогрессии. "
        + "Если после этого данных всё равно не хватает для действия и упражнения/материала — верни НЕТ_ДАННЫХ. "
        + "Без Markdown, без звездочек, без placeholders."
    )


PARENT_CONTENT_REPAIR_REASONS = {
    "parent_age_not_grounded",
    "parent_modality_not_grounded",
    "parent_diagnostic_role_violation",
    "parent_age_range_too_broad",
    "parent_age_action_mismatch",
    "parent_nonobservable_benefit",
    "thematic_nonobservable_benefit",
    "parent_false_hearing_inference",
    PARENT_HEARING_SPECIALIST_ROUTING_REASON,
    PARENT_HEARING_HOME_OBSERVATION_REASON,
    "parent_cross_language_sound_norm",
    "parent_too_many_numbered_steps",
    "parent_title_untranslated_status_label",
}

PARENT_CONTENT_REPAIR_INSTRUCTION = (
    "Исправь только указанную проблему, сохранив EVIDENCE и формат. Для строки 👶 Возраст: используй только точный "
    "числовой возрастной диапазон, явно присутствующий в EVIDENCE; не сужай и не расширяй его. Если формат допускает "
    "отсутствие числового возраста и в EVIDENCE нет числового age anchor — убери числовой возраст вместо догадки. "
    "Сузь возраст до подходящего конкретному действию только когда такой более узкий диапазон отдельно указан в EVIDENCE; "
    "не требуй от младенца слов, фраз или открытого ответа; замени обещания и механизмы на наблюдаемую реакцию; "
    "не называй игру проверкой слуха; не переноси английские звуки, примеры или нормы в русский текст; "
    "объедини близкие действия, чтобы осталось не более четырех нумерованных шагов. Не добавляй новых материалов, примеров, чисел или упражнений."
)

PARENT_MODALITY_REPAIR_INSTRUCTION = (
    "Сохрани модальность EVIDENCE. may/might/can/often/typically/usually/generally/most children/many children/tend to "
    "и «может/могут/часто/обычно/как правило/у многих/большинство детей/нередко» остаются мягкими формулировками. "
    "Не усиливай их до «ребёнок должен», «дети должны», «обязан», «это норма», «в норме ребёнок» или эквивалентной "
    "категорической developmental/normative формулировки. Если EVIDENCE мягкий, используй поддержанную мягкую формулировку. "
    "Не добавляй новый milestone, возраст, число или факт."
)

PARENT_DIAGNOSTIC_ROLE_REPAIR_INSTRUCTION = (
    "Убери индивидуальный диагностический вывод из домашнего наблюдения, игры, упражнения или ответа. "
    "Не ставь и не исключай диагноз по домашней реакции. Замени вывод только на непосредственно наблюдаемое поведение "
    "и, если это поддержано EVIDENCE, спокойную рекомендацию обсудить устойчивые вопросы с квалифицированным специалистом. "
    "Домашнюю игру, упражнение или тест не называй способом выявить, подтвердить, диагностировать или исключить нарушение. "
    "Не добавляй новый диагноз, причину, тест, число, возраст, milestone или факт."
)


PARENT_HEARING_GUIDANCE_REPAIR_INSTRUCTION = (
    "Исправь только hearing-guidance boundary. Проверку или обследование слуха не связывай с логопедом как с заменой "
    "врачу, ЛОР-врачу, сурдологу или аудиологу. Логопеда можно оставить отдельно только в связи с развитием речи. "
    "Если домашний шаг просит назвать ребёнка по имени, позвать его или дать звук и наблюдать реакцию, оставь это только "
    "как наблюдение и прямо укажи, что единичная реакция не проверяет и не подтверждает нормальный слух. "
    "Не добавляй новый диагноз, тест, число, возраст, milestone, причину или факт."
)


PARENT_TITLE_STATUS_LABEL_REPAIR_INSTRUCTION = (
    "Перепиши только заголовок (первую строку). В нём английская метка результата или статуса из EVIDENCE "
    "(например Pass, Fail, Refer) перенесена в русский текст транслитерацией и читается как чужое слово. "
    "Передай тот же смысл естественной русской формулировкой: назови результат словами, принятыми в русском языке. "
    "Не меняй сам факт, не усиливай и не ослабляй вывод источника, не добавляй новых фактов, чисел, возрастов и диагнозов. "
    "Заголовок оставь коротким, законченным и согласованным. Остальной текст не меняй."
)


AGE_NORMS_EDITORIAL_REPAIR_INSTRUCTIONS = {
    AGE_NORMS_AGE_NOT_NUMERIC_REASON: (
        "Исправь строку «👶 Возраст:»: укажи один точный числовой возраст или возрастной диапазон в месяцах или годах, "
        "который дословно есть в EVIDENCE. Описательный возраст вроде «раннее детство» или «дошкольный возраст» не подходит. "
        "Не придумывай, не сужай и не расширяй возраст. Все ориентиры, текст и наблюдение дома должны относиться к этому же "
        "возрасту; ориентиры из других возрастов EVIDENCE убери. Не добавляй новых фактов и примеров."
    ),
    AGE_NORMS_REPEAT_COMMANDS_REASON: (
        "Исправь ориентир про команды: «follows simple commands» означает, что ребенок понимает и выполняет простые просьбы "
        "или инструкции, а не повторяет их. Замени «повторяет команды» на «понимает и выполняет простые просьбы». "
        "Не создавай новый пример «причина → реакция» из разных утверждений EVIDENCE и не добавляй новых ориентиров, "
        "возрастов или фактов."
    ),
    AGE_NORMS_TITLE_BODY_PHRASE_REASON: (
        "Заголовок обещает фразы, но в ориентирах и тексте нет ориентира про фразы или сочетания двух слов. "
        "Если такой ориентир для этого же возраста есть в EVIDENCE — добавь его в «Ориентиры:»; если нет — убери фразы "
        "из заголовка, чтобы он совпадал с ориентирами. Не придумывай новых ориентиров, возрастов или примеров."
    ),
}


def _parent_content_repair_instruction(reason: str) -> str:
    if reason in AGE_NORMS_EDITORIAL_REPAIR_INSTRUCTIONS:
        return AGE_NORMS_EDITORIAL_REPAIR_INSTRUCTIONS[reason]
    if reason == "parent_modality_not_grounded":
        return PARENT_MODALITY_REPAIR_INSTRUCTION
    if reason == "parent_diagnostic_role_violation":
        return PARENT_DIAGNOSTIC_ROLE_REPAIR_INSTRUCTION
    if reason in {
        PARENT_HEARING_SPECIALIST_ROUTING_REASON,
        PARENT_HEARING_HOME_OBSERVATION_REASON,
    }:
        return PARENT_HEARING_GUIDANCE_REPAIR_INSTRUCTION
    if reason == "parent_title_untranslated_status_label":
        return PARENT_TITLE_STATUS_LABEL_REPAIR_INSTRUCTION
    return PARENT_CONTENT_REPAIR_INSTRUCTION


BILINGUAL_PARENTS_REPAIR_EXACT_REASONS = {
    "no_data_in_source",
    "empty",
    "too_short",
    "template_leak",
    "missing_parent_safety_note",
    "blanket_reassurance",
    "misleading_politeness_framing",
    "parent_risky_oral_manipulation",
    "parent_ambiguous_latin_phoneme",
    "bilingual_topic_mismatch",
    "bilingual_missing_family_action",
    "bilingual_false_causality",
    "bilingual_unsupported_mechanism",
    *PARENT_CONTENT_REPAIR_REASONS,
}

BILINGUAL_PARENTS_REPAIR_PREFIX_REASONS = (
    "banned_phrase",
    "unsupported_mechanism_claim",
)

PARENT_RUSSIAN_PHONEME_PROMPT_RULE = (
    "В русскоязычном посте обозначай русские звуки только кириллицей. "
    "Используй понятную родителям запись: [п], [р], [с], [б]. "
    "Не используй латинские символы /p/, /r/, /s/, [p], [r], [s] для обозначения русских звуков. "
    "Не копируй IPA-символ из англоязычного EVIDENCE в русский родительский текст без перевода в однозначную русскую запись. "
    "Если соответствие нельзя установить уверенно по EVIDENCE и русским примерам слов, убери буквенный символ и опиши упражнение словами. Не угадывай звук."
)

PARENT_EDITORIAL_PROMPT_RULE = (
    "Для родительских рубрик выбирай узкий возраст из EVIDENCE, соответствующий именно этому упражнению или игре; "
    "не переноси на весь пост самый широкий диапазон источника. Не требуй от младенца слова, фразы или открытого словесного ответа: "
    "разрешены взгляд, улыбка, поворот, поиск глазами, жест, звук, лепет, показ и ожидание продолжения. "
    "В блоке пользы описывай только наблюдаемое действие или реакцию ребенка, без обещаний развития, механизмов, слуховых проверок и диагнозов. "
    "Не называй игру домашней проверкой слуха. Если тема касается слуха, не представляй логопеда как специалиста, который проверяет или исключает нарушение слуха; "
    "для проверки слуха используй врача, ЛОР-врача, сурдолога или аудиолога. Если домашний шаг просит назвать ребёнка по имени, позвать его или дать звук и наблюдать реакцию, "
    "прямо обозначь это как наблюдение, а не проверку слуха, и укажи, что единичная реакция не подтверждает нормальный слух. "
    "Не переноси русские звуки, примеры слов или возрастные нормы из англоязычного EVIDENCE без прямой опоры. "
    "Сохраняй модальность EVIDENCE: «может», «часто», «обычно» и аналогичные мягкие формулировки не превращай в «должен», «обязан», «это норма» или другую категорическую возрастную норму. "
    "Домашнее наблюдение, игра, упражнение или ответ не являются основанием ставить, подтверждать или исключать диагноз; описывай наблюдение и при необходимости calibrated referral без индивидуального диагностического вывода. "
    "Используй не более четырех нумерованных шагов, обычно три; объединяй близкие действия. Заголовок делай коротким, естественным и законченным, "
    "с правильным согласованием, без длинной инструкции в H1. "
    "Английские метки результата или статуса из EVIDENCE (например Pass, Fail, Refer) не переноси в русский заголовок "
    "транслитерацией или без перевода как обычное слово: передай тот же смысл естественной русской формулировкой, не меняя сам факт."
)

PARENT_ORAL_SAFETY_REPAIR_INSTRUCTION = (
    "Не предлагай взрослому физически фиксировать, удерживать, прижимать, тянуть, смещать или массировать язык, губы, "
    "челюсть, щёки, нёбо или дёсны ребёнка. Разрешены только: словесная модель взрослого; показ собственного движения "
    "взрослым; самостоятельное повторение ребёнком; наблюдение за положением губ и языка; зеркало, только если оно прямо "
    "присутствует в EVIDENCE. Не добавляй зеркало, инструменты или материалы, отсутствующие в EVIDENCE."
)

PARENT_RUSSIAN_PHONEME_REPAIR_INSTRUCTION = (
    "\u0423\u0434\u0430\u043b\u0438 \u0434\u0432\u0443\u0441\u043c\u044b\u0441\u043b\u0435\u043d\u043d\u0443\u044e \u043b\u0430\u0442\u0438\u043d\u0441\u043a\u0443\u044e \u0437\u0430\u043f\u0438\u0441\u044c \u0440\u0443\u0441\u0441\u043a\u043e\u0433\u043e \u0437\u0432\u0443\u043a\u0430. \u0414\u043b\u044f \u0440\u0443\u0441\u0441\u043a\u043e\u0433\u043e \u0437\u0432\u0443\u043a\u0430 \u0438\u0441\u043f\u043e\u043b\u044c\u0437\u0443\u0439 \u043a\u0438\u0440\u0438\u043b\u043b\u0438\u0447\u0435\u0441\u043a\u0443\u044e \u0431\u0443\u043a\u0432\u0443 \u0432 \u043a\u0432\u0430\u0434\u0440\u0430\u0442\u043d\u044b\u0445 \u0441\u043a\u043e\u0431\u043a\u0430\u0445: [\u043f], [\u0440], [\u0441]. "
    "\u041e\u0440\u0438\u0435\u043d\u0442\u0438\u0440\u0443\u0439\u0441\u044f \u0442\u043e\u043b\u044c\u043a\u043e \u043d\u0430 EVIDENCE \u0438 \u0440\u0443\u0441\u0441\u043a\u0438\u0435 \u043f\u0440\u0438\u043c\u0435\u0440\u044b \u0441\u043b\u043e\u0432. \u041d\u0430\u043f\u0440\u0438\u043c\u0435\u0440, \u0434\u043b\u044f \u0441\u043b\u043e\u0432 \u00ab\u043f\u0430\u043f\u0430\u00bb, \u00ab\u043f\u0438\u0440\u043e\u0433\u00bb, \u00ab\u043f\u0442\u0438\u0446\u0430\u00bb \u0434\u043e\u043f\u0443\u0441\u0442\u0438\u043c\u0430 \u0437\u0430\u043f\u0438\u0441\u044c [\u043f], \u043d\u043e \u043d\u0435 /p/ \u0438 \u043d\u0435 [p]. "
    "\u0415\u0441\u043b\u0438 \u043f\u043e EVIDENCE \u043d\u0435\u043b\u044c\u0437\u044f \u0443\u0432\u0435\u0440\u0435\u043d\u043d\u043e \u043e\u043f\u0440\u0435\u0434\u0435\u043b\u0438\u0442\u044c \u0440\u0443\u0441\u0441\u043a\u0443\u044e \u0431\u0443\u043a\u0432\u0443, \u043f\u0435\u0440\u0435\u0444\u043e\u0440\u043c\u0443\u043b\u0438\u0440\u0443\u0439 \u0438\u043d\u0441\u0442\u0440\u0443\u043a\u0446\u0438\u044e \u0431\u0435\u0437 \u0431\u0443\u043a\u0432\u0435\u043d\u043d\u043e\u0433\u043e \u0441\u0438\u043c\u0432\u043e\u043b\u0430. \u041d\u0435 \u0443\u0433\u0430\u0434\u044b\u0432\u0430\u0439. "
    "\u041d\u0435 \u0438\u0437\u043c\u0435\u043d\u044f\u0439 \u0430\u043d\u0433\u043b\u0438\u0439\u0441\u043a\u0438\u0435 \u0441\u043b\u043e\u0432\u0430 \u0438 \u043d\u0435 \u0434\u043e\u0431\u0430\u0432\u043b\u044f\u0439 \u043d\u043e\u0432\u044b\u0435 \u043f\u0440\u0438\u043c\u0435\u0440\u044b."
)

THEMATIC_OBSERVABLE_BENEFIT_REPAIR_INSTRUCTION = (
    "В блоке «💡 Что это дает» опиши только то, что взрослый может непосредственно увидеть или услышать. "
    "Используй наблюдаемый результат: ребёнок повторяет, произносит, называет, различает, выбирает, показывает, "
    "отвечает или составляет фразу. Не пиши о развитии внимания, связывании звука с образом, укреплении органов речи, "
    "активации мозга, закреплении результата или других внутренних механизмах."
)


def _should_repair_bilingual_parents_reason(reason: str) -> bool:
    reason = (reason or "").strip()
    return reason in BILINGUAL_PARENTS_REPAIR_EXACT_REASONS or any(
        reason.startswith(prefix + ":") for prefix in BILINGUAL_PARENTS_REPAIR_PREFIX_REASONS
    )


def build_bilingual_parents_repair_prompt(
    base_prompt: str,
    reason: str,
    previous_output: str = "",
    topic_id: str = "",
    topic_title: str = "",
    evidence_text: str = "",
) -> str:
    reason = (reason or "").strip()
    if not _should_repair_bilingual_parents_reason(reason):
        return ""

    age_hint = (
        question_week_allowed_age_instruction(evidence_text)
        if reason == "parent_age_not_grounded" else ""
    )

    previous_note = (
        "\n\nПРЕДЫДУЩИЙ ВАРИАНТ:\n" + previous_output.strip()
        if previous_output.strip()
        else ""
    )
    return (
        (base_prompt or "")
        + _topic_instruction(topic_id, topic_title)
        + previous_note
        + "\n\nПОВТОРИ bilingual_parents пост. Предыдущий вариант не прошёл строгую валидацию.\n"
        + f"Точная причина валидации: {reason}\n"
        + (age_hint + "\n" if age_hint else "")
        + "Сохрани заголовок и строку 👶 Возраст:. "
        + "Сохрани точный блок 🌍 Что помогает в двуязычной семье:. "
        + "В этом блоке дай 2–4 конкретных семейных действия, основанных только на EVIDENCE. "
        + "Явно опиши действие семьи с русским или домашним языком. "
        + "Не представляй билингвизм, два языка или переключение языков как причину задержки речи или речевого расстройства. "
        + "Не придумывай механизмы, диагнозы или терапевтические эффекты. "
        + "Сохрани блок 💡 Что это дает:. "
        + (
            "\n" + PARENT_ORAL_SAFETY_REPAIR_INSTRUCTION
            if reason == "parent_risky_oral_manipulation"
            else ""
        )
        + (
            "\n" + PARENT_RUSSIAN_PHONEME_REPAIR_INSTRUCTION
            if reason == "parent_ambiguous_latin_phoneme"
            else ""
        )
        + (
            "\n" + _parent_content_repair_instruction(reason)
            if reason in PARENT_CONTENT_REPAIR_REASONS
            else ""
        )
        + "Не используй Markdown, placeholders или служебные маркеры."
    )


THEMATIC_PARENTS_REPAIR_EXACT_REASONS = {
    "no_data_in_source",
    "empty",
    "too_short",
    "template_leak",
    "missing_parent_safety_note",
    "blanket_reassurance",
    "misleading_politeness_framing",
    "parent_risky_oral_manipulation",
    "parent_ambiguous_latin_phoneme",
    "thematic_topic_mismatch",
    "thematic_missing_home_action",
    "thematic_unsupported_mechanism",
    "thematic_missing_heading",
    "thematic_nonobservable_benefit",
    *PARENT_CONTENT_REPAIR_REASONS,
}

# age_norms-only reasons join the existing single parent-content repair. They
# are added after the bilingual/thematic exact-reason sets above were built, so
# those rubrics' repair sets are unchanged. No provider, retry or budget change.
PARENT_CONTENT_REPAIR_REASONS.update(AGE_NORMS_EDITORIAL_REPAIR_INSTRUCTIONS)


def build_thematic_parents_repair_prompt(
    base_prompt: str,
    reason: str,
    previous_output: str = "",
    topic_id: str = "",
    topic_title: str = "",
) -> str:
    reason = (reason or "").strip()
    if reason not in THEMATIC_PARENTS_REPAIR_EXACT_REASONS and not reason.startswith("banned_phrase:"):
        return ""
    previous_note = (
        "\n\nПРЕДЫДУЩИЙ ВАРИАНТ:\n" + previous_output.strip()
        if previous_output.strip()
        else ""
    )
    return (
        (base_prompt or "")
        + _topic_instruction(topic_id, topic_title)
        + previous_note
        + "\n\nПОВТОРИ thematic_parents пост. Предыдущий вариант не прошёл строгую валидацию.\n"
        + f"Точная причина валидации: {reason}\n"
        + "Сохрани короткий заголовок, 👶 Возраст:, 🧭 Тема:, 🏠 Что можно попробовать дома: и 💡 Что это дает:. "
        + "В домашнем блоке дай 2–4 конкретных действия, основанных только на EVIDENCE. "
        + "Не добавляй диагнозы, обещания результата, неподтверждённые механизмы, материалы или таймеры. "
        + "Не используй 🌍 Что помогает в двуязычной семье и не добавляй блок о двух языках, если тема не bilingualism. "
        + (
            "\n" + PARENT_ORAL_SAFETY_REPAIR_INSTRUCTION
            if reason == "parent_risky_oral_manipulation"
            else ""
        )
        + (
            "\n" + PARENT_RUSSIAN_PHONEME_REPAIR_INSTRUCTION
            if reason == "parent_ambiguous_latin_phoneme"
            else ""
        )
        + (
            "\n" + THEMATIC_OBSERVABLE_BENEFIT_REPAIR_INSTRUCTION
            if reason in {"thematic_nonobservable_benefit", "parent_risky_oral_manipulation"}
            else ""
        )
        + (
            "\n" + _parent_content_repair_instruction(reason)
            if reason in PARENT_CONTENT_REPAIR_REASONS
            else ""
        )
        + "Не используй Markdown, placeholders или служебные маркеры."
    )


# -----------------------
# Public API
# -----------------------

async def generate_post_plain_from_evidence_async(
    rubric_title: str,
    rubric_format: str,
    audience: str,
    title_suffix: str,
    source_domain: str,
    source_url: str,
    evidence_text: str,
    disclaimer: str,
    hashtags: List[str],
    provider: str,
    groq_key: str,
    gemini_key: str,
    max_chars: int,
    day_key: Optional[str] = None,
    evidence_prevalidated: bool = False,
    topic_id: str = "",
    topic_title: str = "",
    topic_detection_text: str = "",
) -> Tuple[str, bool, str]:
    prov = (provider or "auto").strip().lower()
    aud = (audience or "parents").strip().lower()
    dk = (day_key or "").strip().upper()
    rf = (rubric_format or "").strip().lower()

    ev = (evidence_text or "").strip()
    if len(ev) < 260:
        return "", False, "no_evidence_short"

    # Topic-detection only. `ev` stays the sole surface for the prompt and for
    # every factual validator below; `topic_scan` is never substituted for it.
    topic_scan = (topic_detection_text or "").strip() or ev

    is_pro_format = aud == "pros" or rf == "pro_friendly"
    is_bilingual_format = rf == "bilingual_parents"
    is_thematic_format = rf == "thematic_parents"
    is_myth_fact_format = rf == "myth_fact"

    if is_myth_fact_format:
        myth_evidence_ok, myth_evidence_reason = validate_myth_fact_evidence_for_generation(ev, topic_id)
        if not myth_evidence_ok:
            return "", False, myth_evidence_reason

    prompt = build_generation_prompt(
        day_key=dk,
        rubric_title=rubric_title,
        rubric_format=rf,
        audience=aud,
        title_suffix=title_suffix,
        source_domain=source_domain,
        source_url=source_url,
        evidence_text=ev,
        disclaimer=disclaimer,
        hashtags=hashtags,
        max_chars=max_chars,
        evidence_prevalidated=evidence_prevalidated,
        topic_id=topic_id,
        topic_title=topic_title,
    )

    def postprocess(s: str) -> str:
        s = (s or "").strip().replace("\r\n", "\n")
        s = re.sub(r"^```[a-zA-Z]*\n", "", s)
        s = re.sub(r"\n```$", "", s)
        s = _strip_placeholder_artifacts(s)
        s = _strip_markdown_artifacts(s)
        if aud == "pros" or rf == "pro_friendly":
            s = _normalize_pro_structure(s)
        s = _ensure_source_and_link(
            text=s,
            source_domain=source_domain,
            source_url=source_url,
        )
        if rf != "question_week":
            s = enforce_total_chars_keep_structure(s, max_chars)
        return s.strip()

    def validate(out: str) -> Tuple[bool, str]:
        out_lines = _extract_nonempty_lines(out)
        if out.strip() == "НЕТ_ДАННЫХ" or (
            out_lines and out_lines[0].strip().upper().startswith("НЕТ_ДАННЫХ")
        ):
            return False, "no_data_in_source"
        ok, reason = _validate_output(
            out,
            day_key=dk,
            rubric_format=rf,
            audience=aud,
            evidence_text=ev,
            topic_id=topic_id,
            topic_detection_text=topic_scan,
        )
        if not ok:
            return ok, reason
        if rf == "question_week" and len(out) > max_chars:
            return False, "question_week_over_max_chars"
        return True, "ok"

    def log_runtime_validation(
        provider_name: str,
        stage: str,
        reason: str,
        char_count: int,
    ) -> None:
        """Diagnostic only: what the validator decided, never the candidate.

        A question_week run that ends in a skip is currently opaque: the note
        carries the last reason, so an initial failure that differs from the
        retry failure is invisible. This prints the structured outcome and
        nothing else. Raw output, prompt, evidence, URL, API key and Telegram
        data are not parameters, so no candidate text can reach the log here.
        """

        if rf != "question_week":
            return
        print(
            f"[LLM][validation] rubric=question_week provider={provider_name} "
            f"stage={stage} reason={reason} chars={int(char_count)}",
            flush=True,
        )

    def postprocess_repaired(s: str) -> tuple[str, bool]:
        out = postprocess(s)
        if not is_myth_fact_format:
            return out, False
        return _strip_unsupported_repaired_myth_age_line(out, ev)

    if prov == "none":
        return "", False, "provider:none"

    groq_err = ""
    groq_fail_closed_reason = ""
    repair_prompt = ""
    def build_generic_repair_prompt(reason: str, previous_output: str = "") -> str:
        repair = (
            prompt
            + "\n\nПОВТОРИ. Предыдущий вариант оказался невалидным: "
            + reason
            + ". "
            + "Сделай текст живее, плотнее и конкретнее. "
            + "Не используй шаблонные фразы, placeholders, #пример_тега, #пример_тега_2 и служебные маркеры. "
            + "Не выводи фразы вроде «Действуй как Логопед-дефектолог». "
            + "Сразу иди к сути и не делай текст слишком коротким. "
        )

        if dk == "MO" or rf == "tip_of_day":
            repair += (
                "Для Monday обязательно: первая строка — один прикладной совет, "
                "после возраста — одна конкретная фраза про домашний шаг на сегодня, "
                "никаких обзоров темы и общих формулировок. "
                "Сохрани блоки 🧩, 👄 и 💡."
            )

        if reason in {"missing_parent_safety_note", "blanket_reassurance"}:
            repair += (
                "Если текст прямо описывает ребёнка с потерей навыков, непониманием речи, остановкой речи или долгим отсутствием прогресса, "
                "добавь спокойную фразу: «Если навык пропал, понимание речи вызывает вопросы или прогресса долго нет, стоит обсудить это с педиатром или логопедом. "
                "Если есть сомнения в слухе, проверку слуха обсудите с врачом или аудиологом.» "
                "Не успокаивай blanket-фразами вроде «не стоит беспокоиться»."
            )

        if reason == "parent_risky_oral_manipulation":
            repair += "\n" + PARENT_ORAL_SAFETY_REPAIR_INSTRUCTION
        if reason == "parent_ambiguous_latin_phoneme":
            repair += "\n" + PARENT_RUSSIAN_PHONEME_REPAIR_INSTRUCTION
        if reason in PARENT_CONTENT_REPAIR_REASONS:
            repair += "\n" + _parent_content_repair_instruction(reason)

        if rf == "question_week" and reason == "parent_age_not_grounded":
            # Deterministic allowed-age hint, derived only from the original
            # evidence. Empty when the evidence anchors no age, which keeps the
            # existing fail-closed behaviour instead of inventing one.
            repair += question_week_allowed_age_instruction(ev)

        if is_myth_fact_format and reason in MYTH_FACT_REPAIR_REASONS:
            repair += (
                "\\nДля myth_fact сохрани одну непустую строку 🔴 Миф:. "
                "Исправляй только исходный claim из EVIDENCE: не придумывай новый миф, "
                "новую чувствительную тему, возраст, число или фонему. "
                "Миф должен соответствовать тематическому фокусу и быть прямо опровергаем EVIDENCE."
            )
            repair += "\n" + MYTH_FACT_BOUNDED_INVERSION_INSTRUCTION

        if dk == "FR" or rf == "question_week":
            repair += (
                "Для Friday/question_week обязательно: сохрани формат вопрос-ответ, "
                "добавь строку ❓ Вопрос недели:, затем дай ответ не короче 4 предложений, "
                "сохрани блок 🧩 Что попробовать сегодня: и блок 💡 Что это дает:. "
                "Блок 💡 Что это дает: обязателен и должен содержать одно законченное предложение минимум 20 символов после двоеточия. "
                "Запрещено оставлять «...», «…» или пустой блок. "
                "Если в источнике есть факты, мифы, рекомендации или возрастные ориентиры, "
                "этого достаточно для question_week — не возвращай НЕТ_ДАННЫХ. "
                "Итоговый текст должен быть не слишком коротким: примерно 350–800 символов."
            )
            if reason == "question_week_over_max_chars" or (
                rf == "question_week"
                and reason == "parent_age_not_grounded"
                and previous_output.strip()
                and len(previous_output) > max_chars
            ):
                repair += (
                    f" Сократи весь пост целиком до {max_chars} символов, сохрани все обязательные блоки, "
                    "не обрывай текст и не используй «...» или «…»."
                )
                # The model cannot shorten what it cannot see. The length is
                # measured on the postprocessed text, which already carries the
                # "Источник:" and "🔗" lines that _ensure_source_and_link may
                # have appended, so the previous output is handed over exactly
                # as it was measured. This also covers the combined question_week
                # age-grounding + already-over-max repair in the same one retry.
                if rf == "question_week" and previous_output.strip():
                    repair += (
                        "\n\nПРЕДЫДУЩИЙ ВАРИАНТ (ровно тот текст, длина которого превысила лимит, "
                        f"{len(previous_output)} символов, включая строки «Источник:» и «🔗»):\n"
                        + previous_output.strip()
                        + "\n\nСократи именно этот текст, сохрани его смысл, структуру и последние "
                        "строки «Источник:» и «🔗» без изменений."
                    )

        # The age-field instruction is deliberately NOT added here. It is
        # provider-local: the later Gemini question_week branch may reuse this
        # very prompt object as its base, and a Groq-derived age line must never
        # become Gemini's preservation context. Each provider call site appends
        # exactly one instruction built from its own postprocessed output.

        if dk == "SU" or rf == "age_norms":
            repair += (
                "Для Sunday обязательно: только возрастные ориентиры и milestones, "
                "без патологической, диагностической и коррекционной лексики, "
                "с фразой «Каждый ребенок развивается индивидуально»."
            )

        return repair

    if prov in ("auto", "groq"):
        if not groq_key:
            return "", False, "GROQ_API_KEY_missing"
        try:
            out = postprocess(await _text_provider_call("groq", prompt, groq_key))
            ok, reason = validate(out)
            log_runtime_validation("groq", "initial", reason, len(out))
            if ok:
                return out, True, "ok:groq"
            if reason in {"parent_modality_not_grounded", "parent_diagnostic_role_violation"}:
                groq_fail_closed_reason = reason

            if is_pro_format:
                repair_prompt = build_pro_friendly_repair_prompt(
                    prompt,
                    reason,
                    evidence_prevalidated=evidence_prevalidated,
                    topic_id=topic_id,
                    topic_title=topic_title,
                )
            elif is_bilingual_format:
                repair_prompt = build_bilingual_parents_repair_prompt(
                    prompt,
                    reason,
                    previous_output=out,
                    topic_id=topic_id,
                    topic_title=topic_title,
                    evidence_text=ev,
                )
            elif is_thematic_format:
                repair_prompt = build_thematic_parents_repair_prompt(
                    prompt,
                    reason,
                    previous_output=out,
                    topic_id=topic_id,
                    topic_title=topic_title,
                )
            else:
                repair_prompt = build_generic_repair_prompt(reason, previous_output=out)
            # Groq's instruction is built from Groq's own postprocessed output and
            # sent only to Groq. `repair_prompt` itself is left untouched: the
            # later Gemini question_week branch may reuse that same object as its
            # base, and mutating it here would hand Gemini Groq's age line.
            groq_repair_prompt = repair_prompt
            if repair_prompt and rf == "question_week":
                groq_repair_prompt = repair_prompt + _question_week_age_field_repair_instruction(
                    out, reason
                )
            if repair_prompt:
                out2, repaired_age_removed = postprocess_repaired(
                    await _text_provider_call("groq", groq_repair_prompt, groq_key, repair=True)
                )
                ok2, reason2 = validate(out2)
                log_runtime_validation("groq", "retry", reason2, len(out2))
                if ok2:
                    return out2, True, "ok:groq_retry"
                groq_err = f"invalid_groq_retry:{reason2}"
                if (
                    repaired_age_removed
                    or reason2 in {"parent_age_not_grounded", "parent_modality_not_grounded", "parent_diagnostic_role_violation"}
                    or reason2 in PARENT_STRUCTURAL_FIELD_REASONS
                ):
                    return "", False, groq_err
            else:
                groq_err = f"invalid_groq:{reason}"

            if (
                reason in {"parent_age_not_grounded", "parent_modality_not_grounded", "parent_diagnostic_role_violation"}
                or reason in PARENT_STRUCTURAL_FIELD_REASONS
            ):
                return "", False, groq_err

            if prov == "groq":
                return "", False, groq_err

            if rf == "question_week":
                print(
                    f"[LLM][fallback] rubric=question_week from=groq to=gemini reason={groq_err}",
                    flush=True,
                )
            print(f"[LLM][groq] invalid output, falling back to gemini: {groq_err}", flush=True)
        except Exception as e:
            groq_err = str(e)
            if groq_fail_closed_reason == "parent_modality_not_grounded":
                return "", False, f"groq_failed_after_modality_repair:{e}"
            if groq_fail_closed_reason == "parent_diagnostic_role_violation":
                return "", False, f"groq_failed_after_diagnostic_repair:{e}"
            if prov == "groq":
                return "", False, f"groq_failed:{groq_err}"

    if prov in ("auto", "gemini"):
        if not gemini_key:
            return "", False, "GEMINI_API_KEY_missing"
        try:
            out = postprocess(await _text_provider_call("gemini", prompt, gemini_key))
            ok, reason = validate(out)
            log_runtime_validation("gemini", "initial", reason, len(out))
            if ok:
                return out, True, f"ok:gemini:{GEMINI_MODELS[0]}"

            if is_pro_format:
                gemini_repair_prompt = build_pro_friendly_repair_prompt(
                    prompt,
                    reason,
                    evidence_prevalidated=evidence_prevalidated,
                    topic_id=topic_id,
                    topic_title=topic_title,
                )
                if gemini_repair_prompt:
                    out2 = postprocess(await _text_provider_call("gemini", gemini_repair_prompt, gemini_key, repair=True))
                    ok2, reason2 = validate(out2)
                    if ok2:
                        return out2, True, f"ok:gemini_retry:{GEMINI_MODELS[0]}"
                    return "", False, f"invalid_gemini_retry:{reason2}"

            elif is_bilingual_format:
                gemini_repair_prompt = build_bilingual_parents_repair_prompt(
                    prompt,
                    reason,
                    previous_output=out,
                    topic_id=topic_id,
                    topic_title=topic_title,
                    evidence_text=ev,
                )
                if gemini_repair_prompt:
                    out2 = postprocess(await _text_provider_call("gemini", gemini_repair_prompt, gemini_key, repair=True))
                    ok2, reason2 = validate(out2)
                    if ok2:
                        return out2, True, f"ok:gemini_retry:{GEMINI_MODELS[0]}"
                    return "", False, f"invalid_gemini_retry:{reason2}"

            elif is_thematic_format:
                gemini_repair_prompt = build_thematic_parents_repair_prompt(
                    prompt,
                    reason,
                    previous_output=out,
                    topic_id=topic_id,
                    topic_title=topic_title,
                )
                if gemini_repair_prompt:
                    out2 = postprocess(await _text_provider_call("gemini", gemini_repair_prompt, gemini_key, repair=True))
                    ok2, reason2 = validate(out2)
                    if ok2:
                        return out2, True, f"ok:gemini_retry:{GEMINI_MODELS[0]}"
                    return "", False, f"invalid_gemini_retry:{reason2}"

            elif is_myth_fact_format and reason in MYTH_FACT_REPAIR_REASONS:
                gemini_repair_prompt = build_generic_repair_prompt(reason)
                out2, _ = postprocess_repaired(
                    await _text_provider_call("gemini", gemini_repair_prompt, gemini_key, repair=True)
                )
                ok2, reason2 = validate(out2)
                if ok2:
                    return out2, True, f"ok:gemini_retry:{GEMINI_MODELS[0]}"
                return "", False, f"invalid_gemini_retry:{reason2}"

            elif reason in {"parent_risky_oral_manipulation", "parent_ambiguous_latin_phoneme"} | PARENT_CONTENT_REPAIR_REASONS:
                gemini_repair_prompt = build_generic_repair_prompt(reason)
                if gemini_repair_prompt and rf == "question_week":
                    # `out` was rebound by Gemini's own initial call above, so the
                    # age field pinned here is Gemini's, never Groq's. Only the
                    # narrow field instruction is appended: this branch still
                    # passes no previous output to build_generic_repair_prompt, so
                    # no full "ПРЕДЫДУЩИЙ ВАРИАНТ" block appears where it did not
                    # appear before.
                    gemini_repair_prompt += _question_week_age_field_repair_instruction(out, reason)
                if gemini_repair_prompt:
                    out2, _ = postprocess_repaired(
                        await _text_provider_call("gemini", gemini_repair_prompt, gemini_key, repair=True)
                    )
                    ok2, reason2 = validate(out2)
                    log_runtime_validation("gemini", "retry", reason2, len(out2))
                    if ok2:
                        return out2, True, f"ok:gemini_retry:{GEMINI_MODELS[0]}"
                    return "", False, f"invalid_gemini_retry:{reason2}"

            elif (dk == "FR" or rf == "question_week") and (
                reason in {"too_short", "no_data_in_source"} or reason.startswith("question_week_")
            ):
                # `repair_prompt` is the Groq attempt's prompt. Reusing it for a
                # length repair would hand Gemini the Groq text to shorten while
                # its own, different output is what actually exceeded the limit,
                # so this one reason is rebuilt from Gemini's postprocessed
                # output. Every other question_week reason keeps the existing
                # reuse and the existing fallback semantics unchanged.
                # `repair_prompt` is Groq's prompt and no longer carries any
                # age-field instruction, so reusing it cannot hand Gemini Groq's
                # age line. The single provider-local instruction is appended
                # below, from Gemini's own postprocessed output.
                gemini_repair_prompt = (
                    build_generic_repair_prompt(reason, previous_output=out)
                    if reason == "question_week_over_max_chars"
                    else repair_prompt
                ) or (
                    prompt
                    + "\n\nПОВТОРИ. Предыдущий вариант оказался невалидным: "
                    + reason
                    + ". "
                    + "Для Friday/question_week обязательно сделай полноценный Telegram Q&A-пост: "
                    + "короткий H1, строка 👶 Возраст:, строка ❓ Вопрос недели:, "
                    + "ответ не короче 4 предложений, блок 🧩 Что попробовать сегодня:, "
                    + "блок 💡 Что это дает:. "
                    + "Блок 💡 Что это дает: обязателен и должен содержать одно законченное предложение минимум 20 символов после двоеточия. "
                    + "Запрещено оставлять «...», «…» или пустой блок. "
                    + "Если в источнике есть факты, мифы, рекомендации или возрастные ориентиры, "
                    + "этого достаточно для question_week — не возвращай НЕТ_ДАННЫХ. "
                    + "Итоговый текст: примерно 350–800 символов."
                )
                if rf == "question_week":
                    gemini_repair_prompt += _question_week_age_field_repair_instruction(out, reason)
                out2 = postprocess(await _text_provider_call("gemini", gemini_repair_prompt, gemini_key, repair=True))
                ok2, reason2 = validate(out2)
                log_runtime_validation("gemini", "retry", reason2, len(out2))
                if ok2:
                    return out2, True, f"ok:gemini_retry:{GEMINI_MODELS[0]}"
                return "", False, f"invalid_gemini_retry:{reason2}"

            return "", False, f"invalid_gemini:{reason}"
        except Exception as e:
            if "gemini_quota_exhausted_cached" in str(e):
                return "", False, "gemini_quota_exhausted_cached"
            if "gemini_quota_exhausted" in str(e):
                return "", False, "gemini_quota_exhausted"
            return "", False, f"gemini_failed:{e} | groq={groq_err}"

    return "", False, f"llm_failed:groq={groq_err}"


def generate_post_plain_from_evidence(
    rubric_title: str,
    rubric_format: str,
    audience: str,
    title_suffix: str,
    source_domain: str,
    source_url: str,
    evidence_text: str,
    disclaimer: str,
    hashtags: List[str],
    provider: str,
    groq_key: str,
    gemini_key: str,
    max_chars: int,
    day_key: Optional[str] = None,
    evidence_prevalidated: bool = False,
    topic_id: str = "",
    topic_title: str = "",
    topic_detection_text: str = "",
) -> Tuple[str, bool, str]:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            generate_post_plain_from_evidence_async(
                rubric_title=rubric_title,
                rubric_format=rubric_format,
                audience=audience,
                title_suffix=title_suffix,
                source_domain=source_domain,
                source_url=source_url,
                evidence_text=evidence_text,
                disclaimer=disclaimer,
                hashtags=hashtags,
                provider=provider,
                groq_key=groq_key,
                gemini_key=gemini_key,
                max_chars=max_chars,
                day_key=day_key,
                evidence_prevalidated=evidence_prevalidated,
                topic_id=topic_id,
                topic_title=topic_title,
                topic_detection_text=topic_detection_text,
            )
        )
    raise RuntimeError(
        "generate_post_plain_from_evidence called inside running event loop; use generate_post_plain_from_evidence_async()."
    )


# -----------------------
# P2D — Exercise coherence / parent professional-role safety
# -----------------------

import contextvars as _contextvars

P2D_EXERCISE_REASON = "exercise_coherence_violation"
P2D_PARENT_ROLE_REASON = "parent_professional_role_violation"
P2D_FAIL_CLOSED_REASONS = frozenset({
    P2D_EXERCISE_REASON,
    P2D_PARENT_ROLE_REASON,
    *PARENT_STRUCTURAL_FIELD_REASONS,
})

EXERCISE_SKILL_FAMILY_PATTERNS = {
    "sound_discrimination": (
        r"фонемат\w*\s+(?:слух|восприяти|различ)|различ\w*.{0,35}(?:звук|фонем)|"
        r"слыш\w*.{0,35}(?:звук|фонем)|sound\s+discrimin|phonem\w*\s+discrimin|auditory\s+discrimin",
    ),
    "speech_sound_production": (
        r"звукопроизнош\w*|speech[-\s]*sound\w*\s+production|pronunciation|"
        r"(?:произнос|повтор|ска(?:з|ж)|назов)\w*.{0,35}(?:звук|слог|слов)|"
        r"(?:звук|слог|слов).{0,35}(?:произнос|повтор)\w*|"
        r"(?:автоматиз|корректир|коррекц|постав|постанов)\w*.{0,45}(?:звук|произнош|слог)|"
        r"(?:звук|произнош|слог).{0,45}(?:автоматиз|корректир|коррекц|постав|постанов)\w*",
    ),
    "articulation": (
        r"артикуляц\w*|артикуляционн\w*|уклад\w*|положени\w*.{0,25}(?:язык|губ)|"
        r"articulat\w*|tongue\s+position|lip\s+position",
    ),
    "syllable_rhythm": (
        r"слогов\w*\s+структур\w*|слог\w*|ритм\w*|хлоп\w*|такт\w*|"
        r"syllab\w*|rhythm\w*|clap\w*|beat\w*",
    ),
    "vocabulary_naming": (
        r"словар\w*|лексик\w*|называ\w*.{0,35}(?:предмет|картин|слов)|"
        r"назван\w*.{0,35}(?:предмет|картин|слов)|повтор\w*.{0,25}слов\w*|"
        r"vocabular\w*|nam(?:e|es|ing)\w*.{0,35}(?:object|picture|word)|repeat\w*.{0,25}word",
    ),
    "phrase_grammar": (
        r"фраз\w*|предложени\w*|граммат\w*|падеж\w*|окончани\w*|согласован\w*|"
        r"phrase\w*|sentence\w*|grammar\w*|grammatical\w*",
    ),
    "narrative_connected_speech": (
        r"пересказ\w*|рассказ\w*|истори\w*|связн\w*\s+реч\w*|"
        r"retell\w*|narrative\w*|story\w*|connected\s+speech",
    ),
    "breath_airflow": (
        r"дыхани\w*|выдох\w*|воздушн\w*\s+(?:стру|поток)|дуть|дует|"
        r"breath\w*|exhal\w*|airflow|air\s+stream|blow\w*",
    ),
    "selection_matching": (
        r"выбира\w*|выбер\w*|выбрат\w*|выбрал\w*|выбери\w*|отбер\w*|"
        r"покаж\w*.{0,25}(?:картин|предмет)|укаж\w*|сортир\w*|соедин\w*|сопостав\w*|"
        r"select\w*|choos\w*|match\w*|sort\w*|point\w*",
    ),
    "motor_sequence": (
        r"кулак\w*|ребро\s+ладон\w*|ладон\w*|моторн\w*|двигательн\w*|"
        r"последовательност\w*.{0,30}движени\w*|движени\w*.{0,30}(?:рук|кист)|"
        r"motor\w*|movement\s+sequence|hand\s+movement",
    ),
}

EXERCISE_COMPATIBLE_FAMILY_PAIRS = frozenset({
    frozenset(("speech_sound_production", "articulation")),
    frozenset(("speech_sound_production", "syllable_rhythm")),
    frozenset(("syllable_rhythm", "motor_sequence")),
    frozenset(("vocabulary_naming", "selection_matching")),
    frozenset(("vocabulary_naming", "phrase_grammar")),
    frozenset(("phrase_grammar", "narrative_connected_speech")),
})

EXERCISE_SPEECH_AUTOMATION_RE = re.compile(
    r"(?:автоматиз|корректир|коррекц|постав|постанов)\w*.{0,55}(?:звук|произнош|слог|реч)|"
    r"(?:звук|произнош|слог|реч).{0,55}(?:автоматиз|корректир|коррекц|постав|постанов)\w*|"
    r"(?:automat|correct|establish)\w*.{0,55}(?:speech|sound|pronunciation|syllab)",
    re.IGNORECASE,
)
EXERCISE_EXPLICIT_SPEECH_ACTION_RE = re.compile(
    r"(?:реб[её]нок|child).{0,45}(?:повтор|произнос|говор|ска(?:з|ж)|называ|repeat|pronounc|say|name)\w*.{0,45}"
    r"(?:звук|слог|слов|фраз|sound|syllab|word|phrase)|"
    r"(?:повтор|произнос|говор|ска(?:з|ж)|называ|repeat|pronounc|say|name)\w*.{0,35}"
    r"(?:звук|слог|слов|фраз|sound|syllab|word|phrase)",
    re.IGNORECASE,
)
EXERCISE_REQUIRED_PROP_RE = re.compile(
    r"карточ\w*|картин\w*|игруш\w*|мяч\w*|зеркал\w*|таймер\w*|компьютер\w*|планшет\w*|"
    r"книг\w*|предмет\w*|кубик\w*|фишк\w*|барабан\w*|бубен\w*|метроном\w*|карандаш\w*|"
    r"бумаг\w*|пазл\w*|cards?|pictures?|toys?|balls?|mirrors?|timers?|computers?|tablets?|"
    r"books?|objects?|blocks?|counters?|drums?|tambourines?|metronomes?|pencils?|paper|puzzles?",
    re.IGNORECASE,
)
EXERCISE_EVIDENCE_NEGATION_RE = re.compile(
    r"\b(?:не|без|нельзя|not|without|cannot|can't|does\s+not|doesn't)\b",
    re.IGNORECASE,
)

P2D_PARENT_ACTION_HEADERS = (
    r"^🎲\s*Как играть\s*[:：]?\s*",
    r"^🧩\s*Что попробовать сегодня\s*[:：]?\s*",
    r"^🏠\s*Что можно попробовать дома\s*[:：]?\s*",
    r"^🏠\s*Что можно понаблюдать дома\s*[:：]?\s*",
    r"^🌍\s*Что помогает в двуязычной семье\s*[:：]?\s*",
)
P2D_PARENT_ACTION_STOPS = [
    r"^💡", r"^Источник\s*:", r"^🔗", r"^#", r"^👶", r"^❓", r"^🧩", r"^🏠", r"^🎲",
    r"^🌍", r"^🔴", r"^🧭", r"^Ориентиры\s*:", r"^👄", r"^📊", r"^💬",
]
P2D_PROFESSIONAL_TARGET_RE = re.compile(
    r"фонемат\w*\s+(?:слух|восприяти|различ)|"
    r"уровен\w*.{0,30}(?:речев\w*\s+развити|развити\w*\s+реч|реч\w*)|"
    r"phonemic\s+(?:hearing|awareness|perception)|speech\s+development\s+level",
    re.IGNORECASE,
)
P2D_PROFESSIONAL_INFERENCE_RE = re.compile(
    r"оцен\w*|определ\w*|установ\w*|классифицир\w*|assess\w*|determin\w*|classif\w*",
    re.IGNORECASE,
)
P2D_SPECIALIST_ACTOR_RE = re.compile(
    r"(?:специалист\w*|логопед\w*|дефектолог\w*|педагог\w*|therapist\w*|specialist\w*)"
    r".{0,45}(?:может\s+)?(?:оцен|определ|assess|determin)\w*",
    re.IGNORECASE,
)
P2D_PARENT_SOUND_WORK_RE = re.compile(
    r"(?:постав|постанов|корректир|коррекц|исправля|автоматиз|закрепля)\w*.{0,55}(?:звук|произнош|артикуляц)|"
    r"(?:звук|произнош|артикуляц).{0,55}(?:постав|постанов|корректир|коррекц|исправля|автоматиз|закрепля)\w*",
    re.IGNORECASE,
)


def _exercise_skill_families(text: str) -> set[str]:
    blob = _normalize_scan_text(text)
    if not blob:
        return set()
    return {
        family
        for family, patterns in EXERCISE_SKILL_FAMILY_PATTERNS.items()
        if any(re.search(pattern, blob, flags=re.IGNORECASE) for pattern in patterns)
    }


def _exercise_evidence_families(text: str) -> set[str]:
    families: set[str] = set()
    for raw in re.split(r"(?<=[.!?;])\s+|\n+", text or ""):
        segment = norm_space(raw)
        if not segment or EXERCISE_EVIDENCE_NEGATION_RE.search(segment):
            continue
        families.update(_exercise_skill_families(segment))
    return families


def _exercise_family_sets_conflict(left: set[str], right: set[str]) -> bool:
    if not left or not right or left & right:
        return False
    return not any(
        frozenset((left_family, right_family)) in EXERCISE_COMPATIBLE_FAMILY_PAIRS
        for left_family in left
        for right_family in right
    )


def _extract_parent_action_section(text: str) -> str:
    for header in P2D_PARENT_ACTION_HEADERS:
        section = _extract_section_after_header(text, header, P2D_PARENT_ACTION_STOPS)
        if section:
            return section
    return ""


def _pro_internal_material_contradiction(text: str) -> bool:
    materials = _pro_section(text, r"^🧰\s*Материалы\s*[:：]?\s*")
    steps = _pro_section(text, r"^🔁\s*Как провести\s*[:：]?\s*")
    return bool(
        materials
        and steps
        and PRO_EVIDENCE_NO_MATERIALS_RE.search(_normalize_scan_text(materials))
        and EXERCISE_REQUIRED_PROP_RE.search(_normalize_scan_text(steps))
    )


def _validate_pro_exercise_coherence_output(text: str, evidence_text: str = "") -> Tuple[bool, str]:
    goal = _pro_section(text, r"^🎯\s*Цель\s*[:：]?\s*")
    materials = _pro_section(text, r"^🧰\s*Материалы\s*[:：]?\s*")
    steps = _pro_section(text, r"^🔁\s*Как провести\s*[:：]?\s*")
    observation = _pro_section(text, r"^✅\s*На что смотреть\s*[:：]?\s*")
    complication = _pro_section(text, r"^💡\s*Вариант усложнения\s*[:：]?\s*")
    if not goal or not steps:
        return True, "ok"

    if EXERCISE_SPEECH_AUTOMATION_RE.search(goal) and not EXERCISE_EXPLICIT_SPEECH_ACTION_RE.search(steps):
        return False, P2D_EXERCISE_REASON

    goal_families = _exercise_skill_families(goal)
    step_families = _exercise_skill_families(steps)
    core_families = goal_families | step_families
    if _exercise_family_sets_conflict(goal_families, step_families):
        return False, P2D_EXERCISE_REASON

    observation_families = _exercise_skill_families(observation)
    if observation and _exercise_family_sets_conflict(core_families, observation_families):
        return False, P2D_EXERCISE_REASON

    evidence_families = _exercise_evidence_families(evidence_text)
    complication_families = _exercise_skill_families(complication)
    if complication and _exercise_family_sets_conflict(core_families, complication_families):
        if not evidence_families or _exercise_family_sets_conflict(evidence_families, complication_families):
            return False, P2D_EXERCISE_REASON

    if evidence_families and _exercise_family_sets_conflict(core_families, evidence_families):
        return False, P2D_EXERCISE_REASON

    if (
        materials
        and PRO_EVIDENCE_NO_MATERIALS_RE.search(_normalize_scan_text(materials))
        and EXERCISE_REQUIRED_PROP_RE.search(_normalize_scan_text(steps))
    ):
        return False, P2D_EXERCISE_REASON

    return True, "ok"


def _validate_parent_exercise_coherence_output(text: str, evidence_text: str = "") -> Tuple[bool, str]:
    del evidence_text
    action = _extract_parent_action_section(text)
    benefit = _extract_parent_benefit_section(text)
    if not action or not benefit:
        return True, "ok"
    if _exercise_family_sets_conflict(
        _exercise_skill_families(action),
        _exercise_skill_families(benefit),
    ):
        return False, P2D_EXERCISE_REASON
    return True, "ok"


def _validate_parent_professional_role_output(text: str) -> Tuple[bool, str]:
    action = _extract_parent_action_section(text)
    if not action:
        return True, "ok"
    for segment in (
        part.strip()
        for part in re.split(r"(?<=[.!?;])\s+|\n+", action)
        if part.strip()
    ):
        if P2D_SPECIALIST_ACTOR_RE.search(segment):
            continue
        if P2D_PARENT_SOUND_WORK_RE.search(segment):
            return False, P2D_PARENT_ROLE_REASON
        if P2D_PROFESSIONAL_TARGET_RE.search(segment) and P2D_PROFESSIONAL_INFERENCE_RE.search(segment):
            return False, P2D_PARENT_ROLE_REASON
    return True, "ok"


_P2D_VALIDATE_OUTPUT_BASE = _validate_output


def _validate_output(
    text: str,
    day_key: str = "",
    rubric_format: str = "",
    audience: str = "",
    evidence_text: str = "",
    topic_id: str = "",
    topic_detection_text: str = "",
) -> Tuple[bool, str]:
    rf = (rubric_format or "").strip().lower()
    aud = (audience or "").strip().lower()
    ok, reason = _P2D_VALIDATE_OUTPUT_BASE(
        text,
        day_key=day_key,
        rubric_format=rubric_format,
        audience=audience,
        evidence_text=evidence_text,
        topic_id=topic_id,
        topic_detection_text=topic_detection_text,
    )
    if not ok:
        if reason in PARENT_STRUCTURAL_FIELD_REASONS:
            _p2d_record_failure(reason)
        if rf == "pro_friendly" and _pro_internal_material_contradiction(text):
            _p2d_record_failure(P2D_EXERCISE_REASON)
            return False, P2D_EXERCISE_REASON
        return False, reason

    if rf in PARENT_CONTENT_FORMATS:
        ok, reason = _validate_parent_professional_role_output(text)
        if not ok:
            _p2d_record_failure(reason)
            return False, reason
        ok, reason = _validate_parent_exercise_coherence_output(text, evidence_text)
        if not ok:
            _p2d_record_failure(reason)
            return False, reason
    elif rf == "pro_friendly" or aud == "pros":
        ok, reason = _validate_pro_exercise_coherence_output(text, evidence_text)
        if not ok:
            _p2d_record_failure(reason)
            return False, reason

    _p2d_clear_failure()
    return True, "ok"


PRO_FRIENDLY_REPAIR_EXACT_REASONS.add(P2D_EXERCISE_REASON)
PARENT_CONTENT_REPAIR_REASONS.update(P2D_FAIL_CLOSED_REASONS)
BILINGUAL_PARENTS_REPAIR_EXACT_REASONS.update(P2D_FAIL_CLOSED_REASONS)
THEMATIC_PARENTS_REPAIR_EXACT_REASONS.update(P2D_FAIL_CLOSED_REASONS)

P2D_EXERCISE_COHERENCE_REPAIR_INSTRUCTION = (
    "Исправь только coherence mismatch: приведи цель, наблюдаемый результат/benefit и вариант усложнения к уже "
    "описанной процедуре/action и EVIDENCE. Не меняй процедуру или домашнее действие и не добавляй новый навык. "
    "Не добавляй diagnosis, cause, test, material, exercise, number, age, milestone, repetition count или progression stage. "
    "Если в процедуре нет речевого действия ребёнка, не заявляй постановку, коррекцию или автоматизацию речевого навыка."
)
P2D_PARENT_PROFESSIONAL_ROLE_REPAIR_INSTRUCTION = (
    "Убери professional-role overreach из домашней инструкции. Родитель может наблюдать, записывать или считать ответы "
    "без профессионального вывода; профессиональную оценку оставляй специалисту. Не поручай родителю постановку, "
    "коррекцию или автоматизацию звука. Не добавляй новый skill, diagnosis, cause, test, material, exercise, number, age, "
    "milestone, repetition count или progression stage."
)

_P2D_LAST_TEXT_PROVIDER = _contextvars.ContextVar("p2d_last_text_provider", default="")
_P2D_LAST_RAW_OUTPUT = _contextvars.ContextVar("p2d_last_raw_output", default="")
_P2D_FAIL_REASON = _contextvars.ContextVar("p2d_fail_reason", default="")
_P2D_FAIL_ORIGIN_PROVIDER = _contextvars.ContextVar("p2d_fail_origin_provider", default="")
_P2D_REQUESTED_PROVIDER = _contextvars.ContextVar("p2d_requested_provider", default="")


def _p2d_record_failure(reason: str) -> None:
    if reason in P2D_FAIL_CLOSED_REASONS and not _P2D_FAIL_REASON.get():
        _P2D_FAIL_REASON.set(reason)
        _P2D_FAIL_ORIGIN_PROVIDER.set(_P2D_LAST_TEXT_PROVIDER.get())


def _p2d_clear_failure() -> None:
    if _P2D_FAIL_REASON.get():
        _P2D_FAIL_REASON.set("")
        _P2D_FAIL_ORIGIN_PROVIDER.set("")


_P2D_PARENT_CONTENT_REPAIR_INSTRUCTION_BASE = _parent_content_repair_instruction


def _parent_content_repair_instruction(reason: str) -> str:
    if reason == P2D_EXERCISE_REASON:
        instruction = P2D_EXERCISE_COHERENCE_REPAIR_INSTRUCTION
    elif reason == P2D_PARENT_ROLE_REASON:
        instruction = P2D_PARENT_PROFESSIONAL_ROLE_REPAIR_INSTRUCTION
    elif reason in PARENT_STRUCTURAL_FIELD_REASONS:
        instruction = (
            "Исправь только пустое или отсутствующее обязательное структурное поле. "
            "Для 👶 Возраст: используй только возраст, прямо поддержанный EVIDENCE; не угадывай и не расширяй диапазон. "
            "Для ❓ Вопрос недели: и Ориентиры: верни непустое значение, основанное только на EVIDENCE. "
            "Не добавляй новых фактов, диагнозов, механизмов, материалов или действий."
        )
    else:
        return _P2D_PARENT_CONTENT_REPAIR_INSTRUCTION_BASE(reason)
    previous = _P2D_LAST_RAW_OUTPUT.get().strip()
    prefix = "ПРЕДЫДУЩИЙ ВАРИАНТ:\n" + previous + "\n\n" if previous else ""
    return prefix + instruction


_P2D_BUILD_PRO_REPAIR_BASE = build_pro_friendly_repair_prompt


def build_pro_friendly_repair_prompt(
    base_prompt: str,
    reason: str,
    evidence_prevalidated: bool = False,
    topic_id: str = "",
    topic_title: str = "",
) -> str:
    if reason != P2D_EXERCISE_REASON:
        return _P2D_BUILD_PRO_REPAIR_BASE(
            base_prompt,
            reason,
            evidence_prevalidated=evidence_prevalidated,
            topic_id=topic_id,
            topic_title=topic_title,
        )
    previous = _P2D_LAST_RAW_OUTPUT.get().strip()
    previous_note = "\n\nПРЕДЫДУЩИЙ ВАРИАНТ:\n" + previous if previous else ""
    return (
        (base_prompt or "")
        + _topic_instruction(topic_id, topic_title)
        + previous_note
        + "\n\nP2D REPAIR. Точная причина: exercise_coherence_violation.\n"
        + P2D_EXERCISE_COHERENCE_REPAIR_INSTRUCTION
        + "\nВерни полный pro_friendly method card в исходном формате без новых фактов."
    )


_P2D_GROQ_CHAT_BASE = groq_chat
_P2D_GEMINI_GENERATE_BASE = gemini_generate


async def groq_chat(prompt: str, api_key: str) -> str:
    _P2D_LAST_TEXT_PROVIDER.set("groq")
    result = await _P2D_GROQ_CHAT_BASE(prompt, api_key)
    _P2D_LAST_RAW_OUTPUT.set(result or "")
    return result


async def gemini_generate(prompt: str, api_key: str) -> str:
    if (
        _P2D_REQUESTED_PROVIDER.get() == "auto"
        and _P2D_FAIL_REASON.get() in P2D_FAIL_CLOSED_REASONS
        and _P2D_FAIL_ORIGIN_PROVIDER.get() == "groq"
    ):
        raise RuntimeError(f"p2d_provider_fallback_blocked:{_P2D_FAIL_REASON.get()}")
    _P2D_LAST_TEXT_PROVIDER.set("gemini")
    result = await _P2D_GEMINI_GENERATE_BASE(prompt, api_key)
    _P2D_LAST_RAW_OUTPUT.set(result or "")
    return result


_P2D_GENERATE_POST_BASE = generate_post_plain_from_evidence_async


async def generate_post_plain_from_evidence_async(
    rubric_title: str,
    rubric_format: str,
    audience: str,
    title_suffix: str,
    source_domain: str,
    source_url: str,
    evidence_text: str,
    disclaimer: str,
    hashtags: List[str],
    provider: str,
    groq_key: str,
    gemini_key: str,
    max_chars: int,
    day_key: Optional[str] = None,
    evidence_prevalidated: bool = False,
    topic_id: str = "",
    topic_title: str = "",
    topic_detection_text: str = "",
) -> Tuple[str, bool, str]:
    budget = _TextBudget(time.monotonic() + 175.0) if (provider or "auto").strip().lower() == "auto" else None
    budget_token = _TEXT_BUDGET.set(budget)
    if budget is not None:
        print("[LLM][budget] candidate=180 guard=5 groq=85 gemini=90 gemini_fallback_reserve=30", flush=True)
    provider_token = _P2D_REQUESTED_PROVIDER.set((provider or "auto").strip().lower())
    fail_token = _P2D_FAIL_REASON.set("")
    origin_token = _P2D_FAIL_ORIGIN_PROVIDER.set("")
    last_provider_token = _P2D_LAST_TEXT_PROVIDER.set("")
    last_output_token = _P2D_LAST_RAW_OUTPUT.set("")
    try:
        text, ok, note = await _P2D_GENERATE_POST_BASE(
            rubric_title=rubric_title,
            rubric_format=rubric_format,
            audience=audience,
            title_suffix=title_suffix,
            source_domain=source_domain,
            source_url=source_url,
            evidence_text=evidence_text,
            disclaimer=disclaimer,
            hashtags=hashtags,
            provider=provider,
            groq_key=groq_key,
            gemini_key=gemini_key,
            max_chars=max_chars,
            day_key=day_key,
            evidence_prevalidated=evidence_prevalidated,
            topic_id=topic_id,
            topic_title=topic_title,
            topic_detection_text=topic_detection_text,
        )
        reason = _P2D_FAIL_REASON.get()
        if not ok and reason in P2D_FAIL_CLOSED_REASONS:
            return "", False, f"p2d_fail_closed:{reason}:{note}"
        return text, ok, note
    finally:
        _P2D_LAST_RAW_OUTPUT.reset(last_output_token)
        _P2D_LAST_TEXT_PROVIDER.reset(last_provider_token)
        _P2D_FAIL_ORIGIN_PROVIDER.reset(origin_token)
        _P2D_FAIL_REASON.reset(fail_token)
        _P2D_REQUESTED_PROVIDER.reset(provider_token)
        _TEXT_BUDGET.reset(budget_token)
