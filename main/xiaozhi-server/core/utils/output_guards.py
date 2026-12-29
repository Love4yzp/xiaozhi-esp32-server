# -*- coding: utf-8 -*-
"""输出护栏编排模块（RawToolLeakGuard + 双层 CJKBackflowGuard）。

封装自 ConnectionHandler 以控制 connection.py 体积，集中处理：
1. ``StreamLeakTracker``：首字与流中（含前导普通文本后接裸 JSON / 任意键顺序）工具泄漏检测；
2. ``apply_raw_tool_leak_guard()``：静默丢弃畸形裸 JSON，最多重试 1 次，失败走本地化兜底；
3. ``translate_reply_to_target_language()``：0-tools 轻量翻译（仅发 system + user，绝不暴露写工具）；
4. ``apply_cjk_backflow_guard()``：语种感知（日语合法汉字+假名不误杀、先解 \\uXXXX 转义）、
   失败绝不放行原文中文，统一返回干净本地化兜底并在后台重预热主前缀；
5. ``guard_direct_text_for_language()``：拦截 ``Action.RESPONSE`` / ``Action.ERROR`` 等直播旁路。
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional

from core.providers.tts.dto.dto import ContentType, SentenceType, TTSMessageDTO
from core.utils.bilingual_session import (
    LANGUAGE_DISPLAY_NAMES,
    has_unwanted_chinese_for_language,
)
from core.utils.domain_vocab import normalize_lang_code
from core.utils.util import extract_json_from_string
from core.utils.write_guard import (
    WriteGuard,
    is_potential_raw_tool_call_prefix,
    is_raw_tool_call_leak,
)

# 任意位置出现潜在裸工具调用 JSON / <tool_call> / 代码块 的触发扫描正则
_MID_STREAM_TRIGGER_RE = re.compile(r"\{|<tool_call|```", re.IGNORECASE)
_TRAILING_PARTIAL_TAG_RE = re.compile(r"(?:<(?:t(?:o(?:o(?:l(?:_(?:c(?:a(?:l(?:l)?)?)?)?)?)?)?)?)?|`{1,2})$", re.IGNORECASE)


def _active_non_zh_lang(conn: Any) -> Optional[str]:
    active = getattr(conn, "session_language", None) or getattr(
        conn, "client_language", None
    )
    norm = normalize_lang_code(active) if active else "zh"
    return norm if norm and norm not in ("zh", "auto") else None


def get_raw_tool_leak_reply(conn: Any) -> str:
    cfg = getattr(conn, "config", None) or {}
    norm = _active_non_zh_lang(conn)
    if norm:
        return cfg.get("raw_tool_leak_reply_en") or WriteGuard.get_raw_tool_leak_fallback("en")
    return cfg.get("raw_tool_leak_reply") or WriteGuard.get_raw_tool_leak_fallback("zh")


def get_translation_fail_reply(conn: Any, target_lang: Optional[str] = None) -> str:
    cfg = getattr(conn, "config", None) or {}
    norm = normalize_lang_code(target_lang or _active_non_zh_lang(conn) or "en")
    if norm not in ("zh", "auto"):
        return cfg.get("translation_fail_reply_en") or WriteGuard.get_translation_fail_fallback("en")
    return cfg.get("translation_fail_reply") or WriteGuard.get_translation_fail_fallback("zh")


class StreamLeakTracker:
    """流式输出裸工具调用泄漏追踪器。

    - 正常纯文本（不含 ``{`` / ``<tool_call`` / ```` ``` ````）保持 **0 延迟** 直推 TTS；
    - 无论在**首包**还是**前导普通文本后的流中**出现 ``{`` / ``<tool_call`` / ```` ``` ````，
      立即切入缓冲挂起态，只把触发前的安全前缀推出，绝不让裸 JSON 片段进入 TTS。
    """

    def __init__(self, active: bool):
        self.active = bool(active)
        self.state = "undecided" if self.active else "clear"
        self.prefix_buf: List[str] = []
        self.held_mid_stream = False

    def feed(
        self,
        chunk: str,
        full_content: str,
        push_fn: Callable[[str], None],
    ) -> None:
        if not self.active:
            push_fn(chunk)
            return

        if self.state == "held":
            # 已进入挂起缓冲态：若仍是开头疑似 < / ` 且被证实不是工具调用，立刻释放
            if not self.held_mid_stream and not is_potential_raw_tool_call_prefix(full_content):
                self.state = "clear"
                joined = "".join(self.prefix_buf) + chunk
                self.prefix_buf.clear()
                push_fn(joined)
            else:
                self.prefix_buf.append(chunk)
            return

        if self.state == "undecided":
            self.prefix_buf.append(chunk)
            joined = "".join(self.prefix_buf)
            if not joined.lstrip():
                return
            if is_potential_raw_tool_call_prefix(joined):
                self.state = "held"
                return
            # 确认首字安全，检查这一块内部是否已夹带 { / <tool_call / ```
            m = _MID_STREAM_TRIGGER_RE.search(joined)
            if m:
                safe_head = joined[: m.start()]
                tail = joined[m.start() :]
                self.prefix_buf.clear()
                if safe_head:
                    push_fn(safe_head)
                self.prefix_buf.append(tail)
                self.state = "held"
                self.held_mid_stream = True
                return
            # 检查块尾是否残留可能是 <tool_call / ``` 的半截前缀
            pm = _TRAILING_PARTIAL_TAG_RE.search(joined)
            if pm:
                safe_head = joined[: pm.start()]
                tail = joined[pm.start() :]
                self.prefix_buf.clear()
                if safe_head:
                    push_fn(safe_head)
                self.prefix_buf.append(tail)
                self.state = "clear"
                return
            self.prefix_buf.clear()
            self.state = "clear"
            push_fn(joined)
            return

        # state == "clear"：0 延迟直推，但持续监视流中出现的 { / <tool_call / ```
        combined = ("".join(self.prefix_buf) + chunk) if self.prefix_buf else chunk
        self.prefix_buf.clear()

        m = _MID_STREAM_TRIGGER_RE.search(combined)
        if m:
            safe_head = combined[: m.start()]
            tail = combined[m.start() :]
            if safe_head:
                push_fn(safe_head)
            self.prefix_buf.append(tail)
            self.state = "held"
            self.held_mid_stream = True
            return

        pm = _TRAILING_PARTIAL_TAG_RE.search(combined)
        if pm:
            safe_head = combined[: pm.start()]
            tail = combined[pm.start() :]
            if safe_head:
                push_fn(safe_head)
            self.prefix_buf.append(tail)
            return

        push_fn(combined)

    @property
    def is_holding(self) -> bool:
        return self.active and (self.state == "held" or bool(self.prefix_buf))

    def get_held_text(self) -> str:
        return "".join(self.prefix_buf)

    def should_suppress_emotion(self, content_arguments: str) -> bool:
        if not self.active:
            return False
        return is_potential_raw_tool_call_prefix(content_arguments) or bool(
            _MID_STREAM_TRIGGER_RE.search(content_arguments or "")
        )


def _is_valid_text_tool_call_payload(content_arguments: str) -> bool:
    extracted = extract_json_from_string(content_arguments)
    if extracted is None:
        return False
    try:
        parsed = json.loads(extracted)
    except Exception:
        return False
    return bool(
        isinstance(parsed, dict)
        and isinstance(parsed.get("name"), str)
        and parsed.get("name").strip()
        and "arguments" in parsed
    )


def _push_tts_middle(conn: Any, current_sentence_id: str, text: str, turn_ctx: Any = None) -> None:
    is_cur = getattr(conn, "_is_turn_current", None)
    get_lock = getattr(conn, "_get_turn_lock", None)
    if callable(get_lock):
        with get_lock():
            if turn_ctx is not None and callable(is_cur) and not is_cur(turn_ctx):
                return
            if turn_ctx is not None:
                turn_ctx.pending_tool_answer = False
                turn_ctx.streamed_tts_text_len += len(text)
            conn.tts.tts_text_queue.put(
                TTSMessageDTO(
                    sentence_id=current_sentence_id,
                    sentence_type=SentenceType.MIDDLE,
                    content_type=ContentType.TEXT,
                    content_detail=text,
                )
            )
    else:
        if turn_ctx is not None and callable(is_cur) and not is_cur(turn_ctx):
            return
        if turn_ctx is not None:
            turn_ctx.pending_tool_answer = False
        conn.tts.tts_text_queue.put(
            TTSMessageDTO(
                sentence_id=current_sentence_id,
                sentence_type=SentenceType.MIDDLE,
                content_type=ContentType.TEXT,
                content_detail=text,
            )
        )


def apply_raw_tool_leak_guard(
    conn: Any,
    stream: Dict[str, Any],
    messages_for_llm: list,
    functions: list,
    current_sentence_id: str,
    depth: int,
    logger: Any,
    tag: str,
    *,
    hold_tts_for_guard: bool = False,
    allow_retry: bool = True,
    turn_ctx: Any = None,
) -> Dict[str, Any]:
    """拦截未走结构化 tool_calls 的畸形裸 JSON / ``<tool_call>`` 泄漏（支持流中泄漏与 WriteGuard 重试产物）。"""
    has_structured = bool(stream.get("tool_calls_list"))
    if (
        not has_structured
        and stream.get("tool_call_flag")
        and stream.get("content_arguments")
        and _is_valid_text_tool_call_payload(stream["content_arguments"])
    ):
        return stream

    raw_text = "".join(stream.get("response_message") or [])
    if not raw_text and stream.get("content_arguments"):
        raw_text = stream["content_arguments"]

    if not has_structured and is_raw_tool_call_leak(raw_text):
        active_lang = _active_non_zh_lang(conn) or "zh"
        fallback = get_raw_tool_leak_reply(conn)
        if allow_retry:
            logger.bind(tag=tag).warning(
                f"[RawToolLeakGuard] 拦截畸形裸 JSON 工具调用泄漏: {raw_text[:200]!r}，触发 1 次轻量重试"
            )
            retry_msgs = list(messages_for_llm) + [
                WriteGuard.build_raw_tool_leak_retry_system_message(
                    functions, language=active_lang
                )
            ]
            if turn_ctx is not None:
                turn_ctx.hold_tts_for_write_guard = hold_tts_for_guard
            try:
                retry_stream = conn._run_llm_stream_with_overflow_retry(
                    retry_msgs,
                    functions,
                    current_sentence_id,
                    depth,
                    turn_ctx=turn_ctx,
                    guard_raw_tool_leak=True,
                )
            except Exception as retry_err:
                logger.bind(tag=tag).error(f"[RawToolLeakGuard] 纠错重试失败: {retry_err}")
                retry_stream = None
            finally:
                if turn_ctx is not None:
                    turn_ctx.hold_tts_for_write_guard = False

            if retry_stream is not None:
                retry_has_structured = bool(retry_stream.get("tool_calls_list"))
                retry_text = "".join(retry_stream.get("response_message") or [])
                if not retry_text and retry_stream.get("content_arguments"):
                    retry_text = retry_stream["content_arguments"]
                if retry_has_structured or (
                    retry_text.strip() and not is_raw_tool_call_leak(retry_text)
                ):
                    stream = retry_stream
                else:
                    logger.bind(tag=tag).warning(
                        f"[RawToolLeakGuard] 重试仍未修复（{retry_text[:120]!r}），使用本地化兜底话术"
                    )
                    stream = {
                        "response_message": [fallback],
                        "tool_call_flag": False,
                        "tool_calls_list": [],
                        "content_arguments": "",
                        "held_for_leak": True,
                        "held_tail_text": fallback,
                    }
            else:
                stream = {
                    "response_message": [fallback],
                    "tool_call_flag": False,
                    "tool_calls_list": [],
                    "content_arguments": "",
                    "held_for_leak": True,
                    "held_tail_text": fallback,
                }
        else:
            logger.bind(tag=tag).warning(
                f"[RawToolLeakGuard] 重试产物仍含畸形裸 JSON 泄漏: {raw_text[:160]!r}，直接替换兜底话术"
            )
            stream = {
                "response_message": [fallback],
                "tool_call_flag": False,
                "tool_calls_list": [],
                "content_arguments": "",
                "held_for_leak": True,
                "held_tail_text": fallback,
            }

    if (
        not hold_tts_for_guard
        and stream.get("held_for_leak")
        and not stream.get("tool_call_flag")
    ):
        flush_txt = stream.get("held_tail_text")
        if flush_txt is None:
            flush_txt = "".join(stream.get("response_message") or [])
        flush_txt = (flush_txt or "").strip()
        if flush_txt:
            if turn_ctx is not None:
                turn_ctx.pending_tool_answer = False
            _push_tts_middle(conn, current_sentence_id, flush_txt, turn_ctx=turn_ctx)
        stream["held_for_leak"] = False
        stream["held_tail_text"] = ""
    return stream


def translate_reply_to_target_language(
    conn: Any,
    text: str,
    target_lang: str,
    logger: Any,
    tag: str,
) -> Optional[str]:
    """0-tools 轻量翻译（仅发 system + user 两条消息，不传 tools，绝无二次写风险）。"""
    if not text or getattr(conn, "llm", None) is None:
        return None
    norm = normalize_lang_code(target_lang)
    display = LANGUAGE_DISPLAY_NAMES.get(norm, norm)
    if norm == "ja":
        sys_content = (
            f"Express the following assistant reply in brief, natural spoken {display}. "
            "Use standard Japanese kanji and kana; do NOT copy Chinese phrasing verbatim. "
            "Output ONLY the Japanese reply. Keep all numbers, SKUs, model codes, and location codes exact."
        )
    else:
        sys_content = (
            f"Translate the following assistant reply into brief, natural spoken {display}. "
            f"Output ONLY the translation in {display} with ZERO Chinese characters. "
            "Keep all numbers, SKUs, model codes, and location codes exact."
        )
    messages = [
        {"role": "system", "content": sys_content},
        {"role": "user", "content": text},
    ]
    try:
        parts: List[str] = []
        for chunk in conn.llm.response(conn.session_id, messages):
            if isinstance(chunk, str):
                parts.append(chunk)
            elif isinstance(chunk, (tuple, list)) and chunk and isinstance(chunk[0], str):
                parts.append(chunk[0])
            elif isinstance(chunk, dict) and isinstance(chunk.get("content"), str):
                parts.append(chunk["content"])
        translated = "".join(parts).strip()
        return translated or None
    except Exception as e:
        logger.bind(tag=tag).warning(
            f"[CJKGuard] 0-tools 翻译兜底异常 (lang={norm}): {e}"
        )
        return None


def guard_direct_text_for_language(
    conn: Any,
    text: str,
    logger: Any,
    tag: str,
    *,
    schedule_warmup: bool = True,
) -> str:
    """拦截 ``Action.RESPONSE`` / ``Action.ERROR`` / 选单播报等直出旁路的中文泄漏。

    - 中文 / ``auto`` 会话直接原样返回；
    - 非中文会话无不合语种中文直接返回；
    - 若含不合语种中文（含 ``\\uXXXX`` 转义），走 0-tools 翻译；失败或残余中文绝不放行原文，
      返回本地化安全兜底话术。
    """
    active_lang = _active_non_zh_lang(conn)
    if not active_lang or not text or not has_unwanted_chinese_for_language(text, active_lang):
        return text
    logger.bind(tag=tag).warning(
        f"[CJKGuard] 非中文模式({active_lang})直出文本含中文，触发 0-tools 翻译: {text[:160]!r}"
    )
    translated = translate_reply_to_target_language(conn, text, active_lang, logger, tag)
    if schedule_warmup:
        warm = getattr(conn, "_schedule_llm_prefix_warmup", None)
        if callable(warm):
            warm("post_translate")
    if translated and not has_unwanted_chinese_for_language(translated, active_lang):
        return translated
    logger.bind(tag=tag).warning(
        f"[CJKGuard] 0-tools 翻译失败或仍有残余中文 (lang={active_lang})，改用安全兜底话术"
    )
    return get_translation_fail_reply(conn, active_lang)


def apply_cjk_backflow_guard(
    conn: Any,
    stream: Dict[str, Any],
    target_lang: str,
    current_sentence_id: str,
    logger: Any,
    tag: str,
    *,
    turn_ctx: Any = None,
) -> Dict[str, Any]:
    """Layer 2 硬拦截：非中文会话 ``depth > 0`` 含中文工具结果回流时确保 0% 不合语种中文漏进 TTS。"""
    if WriteGuard.has_real_tool_call(stream.get("tool_calls_list")):
        return stream

    from core.utils.turn_guard import extract_stream_candidate_text

    cand = extract_stream_candidate_text(stream, conn._extract_direct_answer_response)
    if not cand:
        return stream

    if has_unwanted_chinese_for_language(cand, target_lang):
        logger.bind(tag=tag).warning(
            f"[CJKGuard] 非中文模式({target_lang}) depth>0 仍含中文，触发 0-tools 翻译兜底: {cand[:160]!r}"
        )
        translated = translate_reply_to_target_language(
            conn, cand, target_lang, logger, tag
        )
        if translated and not has_unwanted_chinese_for_language(translated, target_lang):
            final_txt = translated
        else:
            # 绝不放行原文中文或含残余中文的翻译
            logger.bind(tag=tag).warning(
                f"[CJKGuard] 0-tools 翻译失败或仍有残余中文 (lang={target_lang})，改用本地化安全兜底"
            )
            final_txt = get_translation_fail_reply(conn, target_lang)

        stream = {
            "response_message": [final_txt],
            "tool_call_flag": False,
            "tool_calls_list": [],
            "content_arguments": "",
            "held_for_leak": False,
            "held_tail_text": "",
        }
        if turn_ctx is not None:
            turn_ctx.pending_tool_answer = False
        _push_tts_middle(conn, current_sentence_id, final_txt, turn_ctx=turn_ctx)
        warm = getattr(conn, "_schedule_llm_prefix_warmup", None)
        if callable(warm):
            warm("post_translate")
        return stream

    # 无不合语种中文：direct_answer 交由后续分支一次性推送 TTS（_da_sent=0），纯文本在此直推
    if not stream.get("tool_call_flag") and stream.get("response_message"):
        flush_txt = "".join(stream["response_message"]).strip()
        if flush_txt:
            if turn_ctx is not None:
                turn_ctx.pending_tool_answer = False
            _push_tts_middle(conn, current_sentence_id, flush_txt, turn_ctx=turn_ctx)
    return stream
