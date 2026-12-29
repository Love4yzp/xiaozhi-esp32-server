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
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_NON_ASCII_SPLIT_RE = re.compile(r"[^\x20-\x7e]+")
_STRIP_OUTER_PUNCT = " \t\r\n,.;:()[]{}<>\"'~|·`"
_ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
# 标准 ISO-639-1（2 位字母）或 BCP-47 短码（如 zh-CN / en-US / de-DE / zh-Hans-CN）
_BCP47_SHORT_RE = re.compile(r"^[A-Za-z]{2}(?:[-_][A-Za-z0-9]{2,8}){0,3}$")

_LANG_ALIASES = {
    "auto": "auto",
    "detect": "auto",
    "default": "auto",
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

# 进程级 TTL 缓存：(endpoint_url, scope_namespace, scope_id) -> (monotonic_ts, tuple_of_terms)
# scope_namespace 严格区分权威服务端/显式配置作用域 ("scope") 与本地兜底标识 ("local")，
# 彻底杜绝本地 device_id/agent_id 与服务端权威 data.scope_id 碰撞导致跨租户串词表。
_VOCAB_CACHE_LOCK = threading.Lock()
_VOCAB_CACHE: Dict[Tuple[str, str, str], Tuple[float, Tuple[str, ...]]] = {}
_VOCAB_CACHE_MAX_ENTRIES = 512
_VOCAB_ERROR_STATUSES = frozenset({"error", "failed", "fail", "denied", "forbidden"})


def sanitize_vocab_text(text: Optional[str]) -> str:
    """移除 ``\\x00`` 及所有控制字符（``[\\x00-\\x1f\\x7f]``）并折叠空白。"""
    if not text or not isinstance(text, str):
        return ""
    cleaned = _CONTROL_CHARS_RE.sub(" ", text)
    return " ".join(cleaned.split()).strip()


def clamp_max_context_chars(value: Any, *, default: int = DEFAULT_MAX_CONTEXT_CHARS) -> int:
    """将 ``domain_vocab_max_chars`` 严格钳制到 ``[1, 4096]``（防 OVS WS 1008 拒连与 .inf 溢出）。"""
    if isinstance(value, bool):
        parsed = int(default)
    else:
        try:
            parsed = int(value)
        except (TypeError, ValueError, OverflowError):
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


def redact_url_credentials(url: Optional[str]) -> str:
    """脱敏 URL 中的 query string、fragment 与 userinfo 凭证，解析异常时 fail-closed 返回常量占位。"""
    if not url or not isinstance(url, str):
        return "unknown"
    try:
        parsed = urlparse(url)
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = parsed.port
        netloc = f"{host}:{port}" if port is not None else host
        if not parsed.scheme and not netloc:
            if "@" in url:
                return "<redacted-url>"
            return parsed.path.split("?", 1)[0] or "unknown"
        return urlunparse((parsed.scheme, netloc, parsed.path, "", "", ""))
    except Exception:
        return "<redacted-url>"


def _parse_opaque_scope_id(scope_id: Any) -> Tuple[Optional[str], bool]:
    """按不透明标识解析 scope_id：严禁折叠空白（防 "North  Plant" 与 "North Plant" 撞桶）。

    - ``None`` 或纯空白字符串视为未配置，返回 ``(None, True)``；
    - 非字符串或含 C0/DEL/C1 控制字符视为非法，返回 ``(None, False)``；
    - 其余原样返回 ``(scope_id, True)``。
    """
    if scope_id is None:
        return None, True
    if not isinstance(scope_id, str):
        return None, False
    if _CONTROL_CHARS_RE.search(scope_id):
        return None, False
    if not scope_id.strip():
        return None, True
    return scope_id, True


def _normalize_scope_id(scope_id: Optional[str]) -> str:
    if scope_id is None:
        return ""
    raw = str(scope_id)
    if _CONTROL_CHARS_RE.search(raw) or not raw.strip():
        return ""
    return raw


def _normalize_scope_namespace(namespace: Optional[str]) -> str:
    norm = (namespace or "scope").strip().lower()
    return "local" if norm == "local" else "scope"


def resolve_explicit_vocab_scope_id(
    conn: Any = None, config: Optional[dict] = None
) -> str:
    """仅返回显式配置 ``vocab_scope_id`` 或已核验的权威 ``conn._vocab_scope_id``，保留不透明字符串身份。"""
    cfg = config if isinstance(config, dict) else (getattr(conn, "config", None) or {})
    val, ok = _parse_opaque_scope_id(cfg.get("vocab_scope_id"))
    if ok and val:
        return val
    if conn is not None:
        for attr in ("_vocab_scope_id", "vocab_scope_id"):
            cval, cok = _parse_opaque_scope_id(getattr(conn, attr, None))
            if cok and cval:
                return cval
    return ""


def resolve_vocab_cache_binding(
    conn: Any = None, config: Optional[dict] = None
) -> Optional[Tuple[str, str]]:
    """解析 ``(scope_namespace, scope_id)`` 缓存绑定，先全量校验所有已提供标识，再按优先级选取。

    任意一个已提供的显式 ``vocab_scope_id`` 或本地 ``agent_id``/``device_id`` 非法（非字符串或含控制字符）
    均直接返回 ``None``，绝不回落至 ``("local", "")`` 或忽略低优先级非法字段。
    """
    cfg = config if isinstance(config, dict) else (getattr(conn, "config", None) or {})
    explicit_raws: List[Any] = []
    for key in ("vocab_scope_id", "_vocab_scope_id"):
        if key in cfg:
            explicit_raws.append(cfg.get(key))
    if conn is not None:
        for attr in ("_vocab_scope_id", "vocab_scope_id"):
            explicit_raws.append(getattr(conn, attr, None))

    local_raws: List[Any] = []
    for key in ("agent_id", "device_id"):
        if key in cfg:
            local_raws.append(cfg.get(key))
    if conn is not None:
        for attr in ("agent_id", "device_id"):
            local_raws.append(getattr(conn, attr, None))

    selected_explicit: Optional[str] = None
    for raw in explicit_raws:
        if raw is None:
            continue
        val, ok = _parse_opaque_scope_id(raw)
        if not ok:
            return None
        if val and selected_explicit is None:
            selected_explicit = val

    selected_local: Optional[str] = None
    for raw in local_raws:
        if raw is None:
            continue
        val, ok = _parse_opaque_scope_id(raw)
        if not ok:
            return None
        if val and selected_local is None:
            selected_local = val

    if selected_explicit is not None:
        return ("scope", selected_explicit)
    if selected_local is not None:
        return ("local", selected_local)
    return ("local", "")


def resolve_vocab_scope_id(conn: Any = None, config: Optional[dict] = None) -> str:
    """解析词表缓存租户/作用域键（优先显式 ``vocab_scope_id`` / ``agent_id`` / ``device_id``）。"""
    binding = resolve_vocab_cache_binding(conn=conn, config=config)
    return binding[1] if binding is not None else ""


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
    *,
    scope_namespace: Optional[str] = None,
) -> None:
    """清空进程级词表缓存（先校验显式 scope_id，非法 scope_id 绝不触发全库清空）。"""
    parsed_sid: Optional[str] = None
    if scope_id is not None:
        parsed_sid, ok = _parse_opaque_scope_id(scope_id)
        if not ok:
            return
    with _VOCAB_CACHE_LOCK:
        if endpoint_url is None:
            if scope_id is None and scope_namespace is None:
                _VOCAB_CACHE.clear()
                return
            norm_scope = parsed_sid or ""
            for key in [
                k
                for k in _VOCAB_CACHE
                if (scope_namespace is None or k[1] == _normalize_scope_namespace(scope_namespace))
                and (scope_id is None or k[2] == norm_scope)
            ]:
                _VOCAB_CACHE.pop(key, None)
            return
        if scope_id is None:
            for key in [
                k
                for k in _VOCAB_CACHE
                if k[0] == endpoint_url
                and (scope_namespace is None or k[1] == _normalize_scope_namespace(scope_namespace))
            ]:
                _VOCAB_CACHE.pop(key, None)
        else:
            norm_scope = parsed_sid or ""
            if scope_namespace is None:
                for ns in ("scope", "local"):
                    _VOCAB_CACHE.pop((endpoint_url, ns, norm_scope), None)
            else:
                _VOCAB_CACHE.pop(
                    (endpoint_url, _normalize_scope_namespace(scope_namespace), norm_scope),
                    None,
                )


def _effective_cache_namespace(
    scope_id: Optional[str], scope_namespace: Optional[str]
) -> Optional[Tuple[str, str]]:
    parsed_sid, ok = _parse_opaque_scope_id(scope_id)
    if not ok:
        return None
    norm_scope = parsed_sid or ""
    if scope_namespace is not None:
        return _normalize_scope_namespace(scope_namespace), norm_scope
    return ("scope" if norm_scope else "local"), norm_scope


def get_cached_vocabulary(
    endpoint_url: str,
    *,
    scope_id: Optional[str] = None,
    scope_namespace: Optional[str] = None,
    ttl_sec: float = DEFAULT_VOCAB_CACHE_TTL_SEC,
    now: Optional[float] = None,
) -> Optional[List[str]]:
    """按 ``(endpoint_url, scope_namespace, scope_id)`` 读取未过期的缓存词表；非法 scope_id 直接拒绝并返回 None。"""
    if not endpoint_url:
        return None
    resolved = _effective_cache_namespace(scope_id, scope_namespace)
    if resolved is None:
        return None
    ns, norm_scope = resolved
    cache_key = (endpoint_url, ns, norm_scope)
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
    scope_namespace: Optional[str] = None,
    ttl_sec: float = DEFAULT_VOCAB_CACHE_TTL_SEC,
    now: Optional[float] = None,
) -> None:
    """写入进程级 ``(endpoint_url, scope_namespace, scope_id)`` 词表缓存并主动清理过期条目；非法 scope_id 直接拒绝。"""
    if not endpoint_url:
        return
    resolved = _effective_cache_namespace(scope_id, scope_namespace)
    if resolved is None:
        return
    ns, norm_scope = resolved
    cache_key = (endpoint_url, ns, norm_scope)
    ts = time.monotonic() if now is None else float(now)
    cleaned = tuple(_dedupe_terms(terms))
    with _VOCAB_CACHE_LOCK:
        if ttl_sec > 0:
            expired = [k for k, (c_at, _) in _VOCAB_CACHE.items() if (ts - c_at) > ttl_sec]
            for k in expired:
                _VOCAB_CACHE.pop(k, None)
        _VOCAB_CACHE[cache_key] = (ts, cleaned)
        if len(_VOCAB_CACHE) > _VOCAB_CACHE_MAX_ENTRIES:
            oldest_key = min(_VOCAB_CACHE.items(), key=lambda kv: kv[1][0])[0]
            _VOCAB_CACHE.pop(oldest_key, None)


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


def _is_vocab_error_dict(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    return bool(
        obj.get("ok") is False
        or obj.get("success") is False
        or obj.get("isError") is True
        or bool(obj.get("error"))
        or str(obj.get("status") or "").strip().lower() in _VOCAB_ERROR_STATUSES
    )


def parse_domain_vocabulary_result_with_scope(
    raw_result: Any,
) -> Tuple[List[str], Optional[str]]:
    """解析 MCP ``get_domain_vocabulary`` 返回的 ``(terms, scope_id)``。

    安全红线：
    - 逐层解包前即校验 ``ok=false`` / ``success=false`` / ``isError=true`` / ``error`` / 失败 ``status``，
      任意一层命中错误包裹立即返回 ``([], None)``；
    - 收集外层、顶层与 ``data.scope_id`` 全部权威作用域标识：若出现任意两个不一致的非空 ``scope_id``，
      直接拒绝整份词表返回 ``([], None)``。
    """
    if raw_result is None:
        return [], None

    collected_scopes: List[str] = []
    obj = raw_result
    for _ in range(4):
        if isinstance(obj, str):
            stripped = obj.strip()
            if not stripped:
                return [], None
            try:
                obj = json.loads(stripped)
            except Exception:
                return [], None
            continue
        if isinstance(obj, dict):
            if _is_vocab_error_dict(obj):
                return [], None
            if "scope_id" in obj:
                raw_sid, sid_ok = _parse_opaque_scope_id(obj.get("scope_id"))
                if not sid_ok:
                    return [], None
                if raw_sid is not None:
                    collected_scopes.append(raw_sid)
            mid_data = obj.get("data")
            if isinstance(mid_data, dict):
                if _is_vocab_error_dict(mid_data):
                    return [], None
                if "scope_id" in mid_data:
                    mid_sid, msid_ok = _parse_opaque_scope_id(mid_data.get("scope_id"))
                    if not msid_ok:
                        return [], None
                    if mid_sid is not None:
                        collected_scopes.append(mid_sid)
            if isinstance(obj.get("content"), list):
                content = obj["content"]
                if content and isinstance(content[0], dict) and "text" in content[0]:
                    obj = content[0]["text"]
                    continue
        break

    if isinstance(obj, list):
        distinct = set(collected_scopes)
        if len(distinct) > 1:
            return [], None
        scope_id = next(iter(distinct), None)
        return _dedupe_terms(obj), scope_id

    if isinstance(obj, dict):
        if _is_vocab_error_dict(obj):
            return [], None
        if "scope_id" in obj:
            raw_sid, sid_ok = _parse_opaque_scope_id(obj.get("scope_id"))
            if not sid_ok:
                return [], None
            if raw_sid is not None:
                collected_scopes.append(raw_sid)
        data = obj.get("data")
        if isinstance(data, dict):
            if _is_vocab_error_dict(data):
                return [], None
            if "scope_id" in data:
                data_sid, dsid_ok = _parse_opaque_scope_id(data.get("scope_id"))
                if not dsid_ok:
                    return [], None
                if data_sid is not None:
                    collected_scopes.append(data_sid)
        distinct = set(collected_scopes)
        if len(distinct) > 1:
            return [], None
        scope_id = next(iter(distinct), None)
        if isinstance(data, dict) and isinstance(data.get("terms"), list):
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
