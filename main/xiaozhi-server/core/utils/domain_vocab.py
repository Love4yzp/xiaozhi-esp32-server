# -*- coding: utf-8 -*-
"""动态领域词表拉取缓存与按语种过滤构建 OVS ASR context。

架构硬约束：
- 零业务硬编码：所有领域热词仅通过只读 MCP 工具 ``get_domain_vocabulary`` 动态拉取；
- 严守 ``language="auto"`` 零热词铁律：处于 ``auto`` 未锁定阶段永远返回空串 ``""``；
- 英文模式严格剥离 CJK 汉字，仅保留纯 ASCII 英文词与型号/规格代码；
- 按 MCP endpoint URL 做进程级 TTL 缓存，避免设备重连反复拉取。
"""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_VOCAB_TOOL_NAME = "get_domain_vocabulary"
DEFAULT_VOCAB_LIMIT = 80
DEFAULT_VOCAB_CACHE_TTL_SEC = 300.0
DEFAULT_MAX_CONTEXT_TERMS = 60
DEFAULT_MAX_CONTEXT_CHARS = 600

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
_NON_ASCII_SPLIT_RE = re.compile(r"[^\x20-\x7e]+")
_STRIP_OUTER_PUNCT = " \t\r\n,.;:()[]{}<>\"'~|·`"
_ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
# 标准 ISO-639-1（2 位字母）或 BCP-47 短码（如 zh-CN / en-US / de-DE / zh-Hans-CN）
_BCP47_SHORT_RE = re.compile(r"^[A-Za-z]{2}(?:[-_][A-Za-z0-9]{2,8}){0,3}$")

_LANG_ALIASES = {
    "auto": "auto",
    "zh": "zh",
    "chinese": "zh",
    "中文": "zh",
    "汉语": "zh",
    "普通话": "zh",
    "en": "en",
    "english": "en",
    "英文": "en",
    "英语": "en",
}

# 进程级 TTL 缓存：endpoint_url -> (monotonic_ts, tuple_of_terms)
_VOCAB_CACHE_LOCK = threading.Lock()
_VOCAB_CACHE: Dict[str, Tuple[float, Tuple[str, ...]]] = {}


def parse_client_language(raw_lang: Any) -> Optional[str]:
    """严格校验并规范化客户端 ``hello.language`` 字段。

    - 接受 ``"auto"``、常见中英文别名，以及标准 ISO-639-1 / BCP-47 短码
      （如 ``"zh-CN"`` -> ``"zh"``、``"en-US"`` -> ``"en"``、``"EN"`` -> ``"en"``、
      ``"ja"`` -> ``"ja"``、``"de-DE"`` -> ``"de"``）；
    - 对缺失、空串、非字符串（如 ``int``/``list``/``dict``/``bool``）或非法格式返回 ``None``。
    """
    if not isinstance(raw_lang, str):
        return None
    cleaned = raw_lang.strip()
    if not cleaned:
        return None
    low = cleaned.lower()
    if low in _LANG_ALIASES:
        return _LANG_ALIASES[low]
    if _BCP47_SHORT_RE.match(cleaned):
        primary = low.split("-")[0].split("_")[0]
        return primary
    return None


def normalize_lang_code(lang: Optional[str]) -> str:
    """将语言标识归一化为 ``"auto"`` / ``"zh"`` / ``"en"`` 或标准小写主标签。"""
    if not lang or not isinstance(lang, str):
        return "auto"
    parsed = parse_client_language(lang)
    if parsed is not None:
        return parsed
    raw = lang.strip().lower()
    if not raw or raw == "auto":
        return "auto"
    return raw.split("-")[0].split("_")[0]


def clear_vocab_cache(endpoint_url: Optional[str] = None) -> None:
    """清空进程级词表缓存（单测或手动刷新使用）。"""
    with _VOCAB_CACHE_LOCK:
        if endpoint_url is None:
            _VOCAB_CACHE.clear()
        else:
            _VOCAB_CACHE.pop(endpoint_url, None)


def get_cached_vocabulary(
    endpoint_url: str,
    *,
    ttl_sec: float = DEFAULT_VOCAB_CACHE_TTL_SEC,
    now: Optional[float] = None,
) -> Optional[List[str]]:
    """按 MCP endpoint URL 读取未过期的缓存词表，未命中/过期返回 None。"""
    if not endpoint_url:
        return None
    ts = time.monotonic() if now is None else float(now)
    with _VOCAB_CACHE_LOCK:
        entry = _VOCAB_CACHE.get(endpoint_url)
        if entry is None:
            return None
        cached_at, terms = entry
        if ttl_sec > 0 and (ts - cached_at) > ttl_sec:
            _VOCAB_CACHE.pop(endpoint_url, None)
            return None
        return list(terms)


def set_cached_vocabulary(
    endpoint_url: str,
    terms: Sequence[str],
    *,
    now: Optional[float] = None,
) -> None:
    """写入进程级词表缓存。"""
    if not endpoint_url:
        return
    ts = time.monotonic() if now is None else float(now)
    cleaned = tuple(_dedupe_terms(terms))
    with _VOCAB_CACHE_LOCK:
        _VOCAB_CACHE[endpoint_url] = (ts, cleaned)


def _dedupe_terms(raw_terms: Sequence[Any]) -> List[str]:
    """清洗并按原顺序去重词条（去除换行符，防止污染 HTTP 请求头）。"""
    result: List[str] = []
    seen = set()
    for item in raw_terms or []:
        if isinstance(item, str):
            text = item
        elif isinstance(item, dict):
            text = (
                item.get("term")
                or item.get("name")
                or item.get("text")
                or item.get("label")
                or ""
            )
            if not isinstance(text, str):
                text = str(text)
        else:
            continue
        cleaned = " ".join(text.replace("\r", " ").replace("\n", " ").split()).strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(cleaned)
    return result


def parse_domain_vocabulary_result(raw_result: Any) -> List[str]:
    """兼容解析 MCP ``get_domain_vocabulary`` 返回格式。

    支持：
    - ``{"terms": [...]}``
    - ``{"data": {"terms": [...]}}``
    - 标准 MCP 包装 ``{"content": [{"type": "text", "text": "{...}"}]}``
    - 上述任意形式的 JSON 字符串，或直接的 ``list[str]``
    """
    if raw_result is None:
        return []

    obj = raw_result
    # 最多解两层：外层 MCP content[0].text + 内层 JSON 字符串
    for _ in range(3):
        if isinstance(obj, str):
            stripped = obj.strip()
            if not stripped:
                return []
            try:
                obj = json.loads(stripped)
            except Exception:
                return []
            continue
        if isinstance(obj, dict) and isinstance(obj.get("content"), list):
            content = obj["content"]
            if content and isinstance(content[0], dict) and "text" in content[0]:
                obj = content[0]["text"]
                continue
        break

    if isinstance(obj, list):
        return _dedupe_terms(obj)

    if isinstance(obj, dict):
        if isinstance(obj.get("terms"), list):
            return _dedupe_terms(obj["terms"])
        data = obj.get("data")
        if isinstance(data, dict) and isinstance(data.get("terms"), list):
            return _dedupe_terms(data["terms"])
        if isinstance(data, list):
            return _dedupe_terms(data)

    return []


def extract_english_vocab_tokens(term: str) -> List[str]:
    """从单个词条中严格提取纯 ASCII 英文词/型号/规格片段（绝不含任何 CJK 字符）。

    示例：
    - ``"螺栓 M4x12"`` -> ``["M4x12"]``
    - ``"Jetson Orin NX 16G"`` -> ``["Jetson Orin NX 16G"]``
    - ``"伺服电机 400W"`` -> ``["400W"]``
    - ``"六角螺母"`` -> ``[]``
    """
    if not term or not isinstance(term, str):
        return []

    out: List[str] = []
    for chunk in _NON_ASCII_SPLIT_RE.split(term):
        cleaned = " ".join(chunk.split()).strip(_STRIP_OUTER_PUNCT)
        if not cleaned:
            continue
        # 严防任何非 ASCII / CJK 混入
        if not cleaned.isascii() or _CJK_RE.search(cleaned):
            continue
        if len(cleaned) < 2 or not _ASCII_ALNUM_RE.search(cleaned):
            continue
        out.append(cleaned)
    return out


def build_ovs_asr_context(
    terms: Sequence[str],
    language: Optional[str],
    *,
    max_terms: int = DEFAULT_MAX_CONTEXT_TERMS,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> str:
    """严格按语种过滤构建 OVS ``X-OVS-ASR-Context`` / ``config.context`` 字符串。

    铁律：
    - ``lang == "auto"``：永远返回 ``""``（绝不向未锁定语种发送任何单语热词）；
    - ``lang == "zh"``：去重保留词条，逗号分隔，受 ``max_terms`` 与 ``max_chars`` 双重上限保护；
    - 非中文语种（``"en"``、``"ja"``、``"de"`` 等）：严格剥离所有 CJK 汉字，
      仅保留纯 ASCII 英文词与型号/规格代码，绝不把中文热词泄漏给非中文语种。
    """
    lang = normalize_lang_code(language)
    if lang == "auto" or not terms:
        return ""

    if lang == "zh":
        candidates = _dedupe_terms(terms)
    else:
        candidates = []
        for t in terms:
            candidates.extend(extract_english_vocab_tokens(t))
        candidates = _dedupe_terms(candidates)

    if not candidates:
        return ""

    sep = ", "
    kept: List[str] = []
    total_len = 0
    for item in candidates:
        if max_terms > 0 and len(kept) >= max_terms:
            break
        added_len = len(item) if not kept else len(sep) + len(item)
        if max_chars > 0 and total_len + added_len > max_chars:
            break
        kept.append(item)
        total_len += added_len

    return sep.join(kept)
