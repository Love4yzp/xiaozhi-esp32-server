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

from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

DEFAULT_VOCAB_TOOL_NAME = "get_domain_vocabulary"
DEFAULT_VOCAB_LIMIT = 80
DEFAULT_VOCAB_CACHE_TTL_SEC = 300.0
DEFAULT_MAX_CONTEXT_TERMS = 60
DEFAULT_MAX_CONTEXT_CHARS = 600
MIN_CONTEXT_CHARS = 1
MAX_CONTEXT_CHARS_LIMIT = 4096

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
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

# 进程级 TTL 缓存：(endpoint_url, scope_id) -> (monotonic_ts, tuple_of_terms)
_VOCAB_CACHE_LOCK = threading.Lock()
_VOCAB_CACHE: Dict[Tuple[str, str], Tuple[float, Tuple[str, ...]]] = {}


def sanitize_vocab_text(text: Optional[str]) -> str:
    """移除 ``\\x00`` 及所有控制字符（``[\\x00-\\x1f\\x7f]``）并折叠空白。"""
    if not text or not isinstance(text, str):
        return ""
    cleaned = _CONTROL_CHARS_RE.sub(" ", text)
    return " ".join(cleaned.split()).strip()


def clamp_max_context_chars(value: Any, *, default: int = DEFAULT_MAX_CONTEXT_CHARS) -> int:
    """将 ``domain_vocab_max_chars`` 严格钳制到 ``[1, 4096]``（防 OVS WS 1008 拒连）。"""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = int(default)
    if parsed < MIN_CONTEXT_CHARS:
        return MIN_CONTEXT_CHARS
    if parsed > MAX_CONTEXT_CHARS_LIMIT:
        return MAX_CONTEXT_CHARS_LIMIT
    return parsed


def truncate_context_chars(context: Optional[str], max_chars: Any = MAX_CONTEXT_CHARS_LIMIT) -> str:
    """清洗控制字符并按 ``[1, 4096]`` 安全上限截断 OVS ASR ``context``。"""
    cleaned = sanitize_vocab_text(context)
    limit = clamp_max_context_chars(max_chars, default=MAX_CONTEXT_CHARS_LIMIT)
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip(" ,")


def strip_context_query_param(url: str) -> str:
    """剥离 WS URL 中预置的 ``context`` 查询参数（忽略大小写），防绕过 ``auto`` 零热词铁律。"""
    if not url or not isinstance(url, str):
        return url
    parsed = urlparse(url)
    if not parsed.query:
        return url
    kept = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() != "context"
    ]
    return urlunparse(parsed._replace(query=urlencode(kept)))


def _normalize_scope_id(scope_id: Optional[str]) -> str:
    if scope_id is None:
        return ""
    return sanitize_vocab_text(str(scope_id))


def resolve_vocab_scope_id(conn: Any = None, config: Optional[dict] = None) -> str:
    """解析词表缓存租户/作用域键（优先显式 ``vocab_scope_id`` / ``agent_id`` / ``device_id``）。"""
    cfg = config if isinstance(config, dict) else (getattr(conn, "config", None) or {})
    for key in ("vocab_scope_id", "agent_id", "device_id"):
        val = cfg.get(key)
        if isinstance(val, str) and val.strip():
            return sanitize_vocab_text(val)
    if conn is not None:
        for attr in ("vocab_scope_id", "agent_id", "device_id"):
            val = getattr(conn, attr, None)
            if isinstance(val, str) and val.strip():
                return sanitize_vocab_text(val)
    return ""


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


def clear_vocab_cache(
    endpoint_url: Optional[str] = None,
    scope_id: Optional[str] = None,
) -> None:
    """清空进程级词表缓存（单测或手动刷新使用）。"""
    with _VOCAB_CACHE_LOCK:
        if endpoint_url is None:
            _VOCAB_CACHE.clear()
            return
        if scope_id is None:
            for key in [k for k in _VOCAB_CACHE if k[0] == endpoint_url]:
                _VOCAB_CACHE.pop(key, None)
        else:
            _VOCAB_CACHE.pop((endpoint_url, _normalize_scope_id(scope_id)), None)


def get_cached_vocabulary(
    endpoint_url: str,
    *,
    scope_id: Optional[str] = None,
    ttl_sec: float = DEFAULT_VOCAB_CACHE_TTL_SEC,
    now: Optional[float] = None,
) -> Optional[List[str]]:
    """按 ``(endpoint_url, scope_id)`` 读取未过期的缓存词表，未命中/过期返回 None。"""
    if not endpoint_url:
        return None
    cache_key = (endpoint_url, _normalize_scope_id(scope_id))
    ts = time.monotonic() if now is None else float(now)
    with _VOCAB_CACHE_LOCK:
        entry = _VOCAB_CACHE.get(cache_key)
        if entry is None:
            return None
        cached_at, terms = entry
        if ttl_sec > 0 and (ts - cached_at) > ttl_sec:
            _VOCAB_CACHE.pop(cache_key, None)
            return None
        return list(terms)


def set_cached_vocabulary(
    endpoint_url: str,
    terms: Sequence[str],
    *,
    scope_id: Optional[str] = None,
    now: Optional[float] = None,
) -> None:
    """写入进程级 ``(endpoint_url, scope_id)`` 词表缓存。"""
    if not endpoint_url:
        return
    cache_key = (endpoint_url, _normalize_scope_id(scope_id))
    ts = time.monotonic() if now is None else float(now)
    cleaned = tuple(_dedupe_terms(terms))
    with _VOCAB_CACHE_LOCK:
        _VOCAB_CACHE[cache_key] = (ts, cleaned)


def _dedupe_terms(raw_terms: Sequence[Any]) -> List[str]:
    """清洗并按原顺序去重词条（移除 NUL 与所有控制字符，防止污染日志/协议）。"""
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
        cleaned = sanitize_vocab_text(text)
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(cleaned)
    return result


def parse_domain_vocabulary_result_with_scope(
    raw_result: Any,
) -> Tuple[List[str], Optional[str]]:
    """解析 MCP ``get_domain_vocabulary`` 返回的 ``(terms, scope_id)``。

    对齐 ``warehouse_system#26``：支持读取 ``data.scope_id`` 或顶层 ``scope_id``。
    """
    if raw_result is None:
        return [], None

    obj = raw_result
    for _ in range(3):
        if isinstance(obj, str):
            stripped = obj.strip()
            if not stripped:
                return [], None
            try:
                obj = json.loads(stripped)
            except Exception:
                return [], None
            continue
        if isinstance(obj, dict) and isinstance(obj.get("content"), list):
            content = obj["content"]
            if content and isinstance(content[0], dict) and "text" in content[0]:
                obj = content[0]["text"]
                continue
        break

    if isinstance(obj, list):
        return _dedupe_terms(obj), None

    if isinstance(obj, dict):
        scope_id: Optional[str] = None
        if isinstance(obj.get("scope_id"), str) and obj["scope_id"].strip():
            scope_id = sanitize_vocab_text(obj["scope_id"])
        data = obj.get("data")
        if isinstance(data, dict):
            if scope_id is None and isinstance(data.get("scope_id"), str) and data["scope_id"].strip():
                scope_id = sanitize_vocab_text(data["scope_id"])
            if isinstance(data.get("terms"), list):
                return _dedupe_terms(data["terms"]), scope_id
        if isinstance(obj.get("terms"), list):
            return _dedupe_terms(obj["terms"]), scope_id
        if isinstance(data, list):
            return _dedupe_terms(data), scope_id

    return [], None


def parse_domain_vocabulary_result(raw_result: Any) -> List[str]:
    """兼容解析 MCP ``get_domain_vocabulary`` 返回格式（仅返回词条列表）。"""
    terms, _ = parse_domain_vocabulary_result_with_scope(raw_result)
    return terms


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

    effective_max_chars = clamp_max_context_chars(max_chars, default=DEFAULT_MAX_CONTEXT_CHARS)
    sep = ", "
    kept: List[str] = []
    total_len = 0
    for item in candidates:
        if max_terms > 0 and len(kept) >= max_terms:
            break
        added_len = len(item) if not kept else len(sep) + len(item)
        if total_len + added_len > effective_max_chars:
            break
        kept.append(item)
        total_len += added_len

    return sep.join(kept)
