# -*- coding: utf-8 -*-
"""Matcha TTS（matcha-icefall-zh-en）英文数字与常见工业规格/单位展开器。

背景：
``matcha-icefall-zh-en`` 的中英混合 G2P 在纯英文句子中遇到阿拉伯数字会按中文读出
（例如 ``"146"`` 念成“一百四十六”）。本模块仅在目标语言为英文且文本不含任何 CJK
汉字时，将整数、小数、单位、规格、库位与型号中的阿拉伯数字展开为自然英文读法；
对任何包含 CJK 汉字的中文或中英混杂文本 100% 原样返回。
"""

from __future__ import annotations

import re
from typing import Optional

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")

_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)
_SCALES = (
    (1_000_000_000, "billion"),
    (1_000_000, "million"),
    (1_000, "thousand"),
)

_ORDINAL_EXCEPTIONS = {
    1: "first",
    2: "second",
    3: "third",
    4: "fourth",
    5: "fifth",
    6: "sixth",
    7: "seventh",
    8: "eighth",
    9: "ninth",
    10: "tenth",
    11: "eleventh",
    12: "twelfth",
    13: "thirteenth",
    20: "twentieth",
    30: "thirtieth",
}

# 单位表：(singular, plural)，区分大小写以准确处理 m(米) vs M、g(克) vs G(GB)
_UNIT_MAP = {
    "kW": ("kilowatt", "kilowatts"),
    "mW": ("milliwatt", "milliwatts"),
    "W": ("watt", "watts"),
    "mV": ("millivolt", "millivolts"),
    "V": ("volt", "volts"),
    "mA": ("milliamp", "milliamps"),
    "A": ("amp", "amps"),
    "TB": ("terabyte", "terabytes"),
    "GB": ("gigabyte", "gigabytes"),
    "MB": ("megabyte", "megabytes"),
    "KB": ("kilobyte", "kilobytes"),
    "G": ("gigabyte", "gigabytes"),
    "GHz": ("gigahertz", "gigahertz"),
    "MHz": ("megahertz", "megahertz"),
    "kHz": ("kilohertz", "kilohertz"),
    "Hz": ("hertz", "hertz"),
    "mm": ("millimeter", "millimeters"),
    "cm": ("centimeter", "centimeters"),
    "km": ("kilometer", "kilometers"),
    "m": ("meter", "meters"),
    "kg": ("kilogram", "kilograms"),
    "g": ("gram", "grams"),
    "ml": ("milliliter", "milliliters"),
    "mL": ("milliliter", "milliliters"),
    "pcs": ("piece", "pieces"),
    "pc": ("piece", "pieces"),
    "%": ("percent", "percent"),
}

# 按长度降序拼接单位正则，确保 mA 优先于 m、GB 优先于 G、mm 优先于 m
_UNIT_KEYS_SORTED = sorted(
    (k for k in _UNIT_MAP if k != "%"), key=len, reverse=True
)
_UNIT_PATTERN = "|".join(re.escape(k) for k in _UNIT_KEYS_SORTED)

# 1) 库位 / 连字符编号：F1-02、B2-10-01
_LOCATION_CODE_RE = re.compile(
    r"\b([A-Za-z]{1,3})(\d{1,3})-(\d{1,4})(?:-(\d{1,4}))?\b"
)
# 2) 前缀-数字连字符编码：A-01、SKU-002
_PREFIX_DASH_NUM_RE = re.compile(r"\b([A-Za-z]{1,4})-(\d{1,4})\b")
# 3) 紧固件/字母前缀规格：M4x12、M6x20x2
_PREFIX_DIM_RE = re.compile(
    r"\b([A-Za-z]{1,3})(\d+(?:\.\d+)?)\s*[xX×]\s*(\d+(?:\.\d+)?)(?:\s*[xX×]\s*(\d+(?:\.\d+)?))?\b"
)
# 4) 纯数字维度规格：4x0.75、10x20x30
_NUM_DIM_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*[xX×]\s*(\d+(?:\.\d+)?)(?:\s*[xX×]\s*(\d+(?:\.\d+)?))?\b"
)
# 5) 负数值 + 单位（如 -5 kg / -2.5 V / -10%），与正数值 + 单位：400W、24V、5A、16G、305m、2.4GHz、50%
_NEG_NUM_UNIT_RE = re.compile(
    rf"(?:(?<=^)|(?<=[\s(\[,;]))-(\d+(?:,\d{{3}})*(?:\.\d+)?)\s*(%|(?:{_UNIT_PATTERN})(?![A-Za-z0-9]))"
)
_NUM_UNIT_RE = re.compile(
    rf"(?<![A-Za-z0-9])(\d+(?:,\d{{3}})*(?:\.\d+)?)\s*(%|(?:{_UNIT_PATTERN})(?![A-Za-z0-9]))"
)
# 6) 序数词：1st、2nd、3rd、4th
_ORDINAL_RE = re.compile(r"\b(\d+)(st|nd|rd|th)\b", re.IGNORECASE)
# 7) 数字-字母混合连字符型号：6204-2RS
_NUM_DASH_ALNUM_RE = re.compile(r"\b(\d{2,6})-(\d+[A-Za-z]+|[A-Za-z]+\d*)\b")
# 8) 字母+数字型号代码：M4、M12、J4012、SKU002、ESP32
_MODEL_CODE_RE = re.compile(r"\b([A-Za-z]{1,6})(\d{1,6})\b")
# 9) 负号 + 数字（仅出现在句首或空白/标点后，避免误伤连字符）
_NEG_NUM_RE = re.compile(r"(?:(?<=^)|(?<=[\s(\[,;]))-(\d+(?:,\d{3})*(?:\.\d+)?)\b")
# 10) 千分位整数 / 小数 / 普通整数
_COMMA_INT_RE = re.compile(r"\b\d{1,3}(?:,\d{3})+\b")
_DECIMAL_RE = re.compile(r"\b\d+\.\d+\b")
_INT_RE = re.compile(r"\b\d+\b")
# 11) 兜底：任何贴在字母旁残留的数字（如 2RS、3D）
_RESIDUAL_DIGITS_RE = re.compile(r"(\d+)")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def is_english_tts_language(language: Optional[str]) -> bool:
    """判断 TTS 目标语言是否为英文。"""
    if not language or not isinstance(language, str):
        return False
    low = language.strip().lower()
    return low in ("en", "english") or low.startswith(("en-", "en_"))


def int_to_words(n: int) -> str:
    """将非负（或负）整数展开为自然英文读法（如 146 -> 'one hundred forty six'）。"""
    if n < 0:
        return f"minus {int_to_words(-n)}"
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _TENS[tens] if rem == 0 else f"{_TENS[tens]} {_ONES[rem]}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        head = f"{_ONES[hundreds]} hundred"
        return head if rem == 0 else f"{head} {int_to_words(rem)}"

    parts = []
    rem = n
    for scale_val, scale_name in _SCALES:
        if rem >= scale_val:
            chunk, rem = divmod(rem, scale_val)
            parts.append(f"{int_to_words(chunk)} {scale_name}")
    if rem > 0:
        parts.append(int_to_words(rem))
    return " ".join(parts)


def decimal_to_words(num_str: str) -> str:
    """将整数或小数字符串展开为英文读法（如 '0.75' -> 'zero point seven five'）。"""
    cleaned = num_str.replace(",", "").strip()
    if "." in cleaned:
        int_part, frac_part = cleaned.split(".", 1)
        int_words = int_to_words(int(int_part)) if int_part else "zero"
        frac_words = " ".join(_ONES[int(ch)] for ch in frac_part if ch.isdigit())
        return f"{int_words} point {frac_words}" if frac_words else int_words
    return int_to_words(int(cleaned))


def spell_code_digits(digits: str, *, prefer_digits_ge: int = 3) -> str:
    """展开编码中的数字段：前导零（如 '02'、'002'）或长编码逐位念，短数字按基数念。"""
    if not digits:
        return ""
    if (len(digits) >= 2 and digits[0] == "0") or len(digits) >= prefer_digits_ge:
        return " ".join(_ONES[int(ch)] for ch in digits)
    return int_to_words(int(digits))


def _number_is_singular(num_str: str) -> bool:
    try:
        return float(num_str.replace(",", "")) == 1.0
    except ValueError:
        return False


def _expand_location_code(m: re.Match) -> str:
    prefix, first_num, second_num, third_num = m.groups()
    parts = [
        f"{prefix} {spell_code_digits(first_num, prefer_digits_ge=4)}",
        "dash",
        spell_code_digits(second_num, prefer_digits_ge=4),
    ]
    if third_num is not None:
        parts.extend(["dash", spell_code_digits(third_num, prefer_digits_ge=4)])
    return " ".join(parts)


def _expand_prefix_dash_num(m: re.Match) -> str:
    prefix, num = m.groups()
    return f"{prefix} dash {spell_code_digits(num, prefer_digits_ge=4)}"


def _expand_prefix_dim(m: re.Match) -> str:
    prefix, d1, d2, d3 = m.groups()
    parts = [f"{prefix} {decimal_to_words(d1)}", "by", decimal_to_words(d2)]
    if d3 is not None:
        parts.extend(["by", decimal_to_words(d3)])
    return " ".join(parts)


def _expand_num_dim(m: re.Match) -> str:
    d1, d2, d3 = m.groups()
    parts = [decimal_to_words(d1), "by", decimal_to_words(d2)]
    if d3 is not None:
        parts.extend(["by", decimal_to_words(d3)])
    return " ".join(parts)


def _expand_neg_num_unit(m: re.Match) -> str:
    num_str, unit = m.groups()
    singular, plural = _UNIT_MAP[unit]
    unit_word = singular if _number_is_singular(num_str) else plural
    return f"minus {decimal_to_words(num_str)} {unit_word}"


def _expand_num_unit(m: re.Match) -> str:
    num_str, unit = m.groups()
    singular, plural = _UNIT_MAP[unit]
    unit_word = singular if _number_is_singular(num_str) else plural
    return f"{decimal_to_words(num_str)} {unit_word}"


def _expand_ordinal(m: re.Match) -> str:
    n = int(m.group(1))
    if n in _ORDINAL_EXCEPTIONS:
        return _ORDINAL_EXCEPTIONS[n]
    words = int_to_words(n)
    if words.endswith("y"):
        return words[:-1] + "ieth"
    if words.endswith("one"):
        return words[:-3] + "first"
    if words.endswith("two"):
        return words[:-3] + "second"
    if words.endswith("three"):
        return words[:-5] + "third"
    if words.endswith("five"):
        return words[:-4] + "fifth"
    if words.endswith("eight"):
        return words + "h"
    if words.endswith("nine"):
        return words[:-1] + "th"
    return words + "th"


def _expand_num_dash_alnum(m: re.Match) -> str:
    num_part, tail = m.groups()
    num_words = spell_code_digits(num_part, prefer_digits_ge=3)
    tail_expanded = _RESIDUAL_DIGITS_RE.sub(
        lambda dm: f" {spell_code_digits(dm.group(1), prefer_digits_ge=3)} ", tail
    ).strip()
    return f"{num_words} dash {tail_expanded}"


def _expand_model_code(m: re.Match) -> str:
    prefix, digits = m.groups()
    return f"{prefix} {spell_code_digits(digits, prefer_digits_ge=3)}"


def _expand_residual_digits(m: re.Match) -> str:
    digits = m.group(1)
    words = spell_code_digits(digits, prefer_digits_ge=3)
    return f" {words} "


def normalize_english_tts_text(text: str) -> str:
    """将纯英文文本中的数字、工业单位、规格与库位代码展开为英文读法。

    硬约束：包含任意 CJK 汉字时 100% 原样返回，绝不触碰中文或中英混杂中文回复。
    """
    if not text or not isinstance(text, str):
        return text
    if _CJK_RE.search(text):
        return text

    out = text
    out = _LOCATION_CODE_RE.sub(_expand_location_code, out)
    out = _PREFIX_DASH_NUM_RE.sub(_expand_prefix_dash_num, out)
    out = _PREFIX_DIM_RE.sub(_expand_prefix_dim, out)
    out = _NUM_DIM_RE.sub(_expand_num_dim, out)
    out = _NEG_NUM_UNIT_RE.sub(_expand_neg_num_unit, out)
    out = _NUM_UNIT_RE.sub(_expand_num_unit, out)
    out = _ORDINAL_RE.sub(_expand_ordinal, out)
    out = _NUM_DASH_ALNUM_RE.sub(_expand_num_dash_alnum, out)
    out = _MODEL_CODE_RE.sub(_expand_model_code, out)
    out = _NEG_NUM_RE.sub(lambda m: f"minus {decimal_to_words(m.group(1))}", out)
    out = _COMMA_INT_RE.sub(lambda m: decimal_to_words(m.group(0)), out)
    out = _DECIMAL_RE.sub(lambda m: decimal_to_words(m.group(0)), out)
    out = _INT_RE.sub(lambda m: int_to_words(int(m.group(0))), out)
    if any(ch.isdigit() for ch in out):
        out = _RESIDUAL_DIGITS_RE.sub(_expand_residual_digits, out)

    out = _MULTI_SPACE_RE.sub(" ", out)
    out = re.sub(r"\s+([,.;:!?])", r"\1", out)
    return out.strip()
