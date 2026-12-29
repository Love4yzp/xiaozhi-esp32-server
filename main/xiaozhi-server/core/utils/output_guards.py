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

import asyncio
import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.providers.tts.dto.dto import ContentType, SentenceType, TTSMessageDTO
from core.utils import textUtils
from core.utils.bilingual_session import (
    LANGUAGE_DISPLAY_NAMES,
    has_unwanted_chinese_for_language,
)
from core.utils.domain_vocab import normalize_lang_code
from core.utils.util import extract_json_from_string
from core.utils.write_guard import (
    STATE_CONFIRMED_NOT_EXECUTED,
    STATE_CONFIRMED_SUCCESS,
    STATE_UNKNOWN,
    WriteGuard,
    is_potential_raw_tool_call_prefix,
    is_raw_tool_call_leak,
)

# 任意位置出现潜在裸工具调用 JSON / <tool_call> / 代码块 的触发扫描正则
_MID_STREAM_TRIGGER_RE = re.compile(r"\{|<tool_call|```", re.IGNORECASE)
_TRAILING_PARTIAL_TAG_RE = re.compile(r"(?:<(?:t(?:o(?:o(?:l(?:_(?:c(?:a(?:l(?:l)?)?)?)?)?)?)?)?)?|`{1,2})$", re.IGNORECASE)


def _active_non_zh_lang(conn: Any, turn_ctx: Any = None) -> Optional[str]:
    snap = getattr(turn_ctx, "session_language", None) if turn_ctx is not None else None
    active = snap or getattr(conn, "session_language", None) or getattr(
        conn, "client_language", None
    )
    norm = normalize_lang_code(active) if active else "zh"
    return norm if norm and norm not in ("zh", "auto") else None


def get_raw_tool_leak_reply(conn: Any, turn_ctx: Any = None) -> str:
    cfg = getattr(conn, "config", None) or {}
    norm = _active_non_zh_lang(conn, turn_ctx=turn_ctx)
    if norm:
        return cfg.get("raw_tool_leak_reply_en") or WriteGuard.get_raw_tool_leak_fallback("en")
    return cfg.get("raw_tool_leak_reply") or WriteGuard.get_raw_tool_leak_fallback("zh")


def _derive_turn_write_state(turn_ctx: Any) -> Optional[str]:
    if turn_ctx is None:
        return None
    if getattr(turn_ctx, "has_partial_write_outcome", False):
        return "partial"
    if getattr(turn_ctx, "write_tool_unknown", False):
        return STATE_UNKNOWN
    if getattr(turn_ctx, "write_tool_failed", False):
        return STATE_CONFIRMED_NOT_EXECUTED
    if getattr(turn_ctx, "write_tool_succeeded", False):
        return STATE_CONFIRMED_SUCCESS
    return None


def get_translation_fail_reply(
    conn: Any,
    target_lang: Optional[str] = None,
    *,
    write_state: Optional[str] = None,
) -> str:
    """按写操作三态返回安全本地化翻译失败兜底话术（已提交/未知/部分写严禁返回诱导重试的 'Please try again'）。"""
    cfg = getattr(conn, "config", None) or {}
    norm = normalize_lang_code(target_lang or _active_non_zh_lang(conn) or "en")
    if write_state is not None:
        get_wg = getattr(conn, "_get_write_guard", None)
        wg = get_wg() if callable(get_wg) else None
        if wg is not None:
            if write_state == STATE_UNKNOWN:
                return wg.get_unknown_write_reply(norm)
            if write_state == "partial":
                return wg.get_partial_write_reply(norm)
            if write_state == STATE_CONFIRMED_NOT_EXECUTED:
                return wg.get_failed_write_reply(norm)
        return WriteGuard.get_translation_fail_fallback(norm, write_state=write_state)
    if norm not in ("zh", "auto"):
        return cfg.get("translation_fail_reply_en") or WriteGuard.get_translation_fail_fallback("en")
    return cfg.get("translation_fail_reply") or WriteGuard.get_translation_fail_fallback("zh")


def validate_translated_reply_for_write_state(
    conn: Any,
    translated: Optional[str],
    target_lang: str,
    *,
    write_state: Optional[str] = None,
) -> str:
    """对 0-tools 翻译结果执行语种 + 写操作三态终检（架构减法 Option A：写操作一律输出确定性三态本地化文案，
    严禁放行可能包含矛盾重试/失败措辞的自由 LLM 译文）。
    """
    if write_state is not None:
        return get_translation_fail_reply(conn, target_lang, write_state=write_state)
    if not translated or has_unwanted_chinese_for_language(translated, target_lang):
        return get_translation_fail_reply(conn, target_lang, write_state=None)
    return translated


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

    def _emit_with_midstream_scan(
        self, text: str, push_fn: Callable[[str], None]
    ) -> None:
        m = _MID_STREAM_TRIGGER_RE.search(text)
        if m:
            safe_head = text[: m.start()]
            tail = text[m.start() :]
            if safe_head:
                push_fn(safe_head)
            self.prefix_buf.append(tail)
            self.state = "held"
            self.held_mid_stream = True
            return

        pm = _TRAILING_PARTIAL_TAG_RE.search(text)
        if pm:
            safe_head = text[: pm.start()]
            tail = text[pm.start() :]
            if safe_head:
                push_fn(safe_head)
            self.prefix_buf.append(tail)
            self.state = "clear"
            return

        self.state = "clear"
        push_fn(text)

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
            # 已进入挂起缓冲态：若仍是开头疑似 < / ` 且被证实不是工具调用，释放前必须重扫流中触发符
            if not self.held_mid_stream and not is_potential_raw_tool_call_prefix(full_content):
                joined = "".join(self.prefix_buf) + chunk
                self.prefix_buf.clear()
                self._emit_with_midstream_scan(joined, push_fn)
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
            self.prefix_buf.clear()
            self._emit_with_midstream_scan(joined, push_fn)
            return

        # state == "clear"：0 延迟直推，但持续监视流中出现的 { / <tool_call / ```
        combined = ("".join(self.prefix_buf) + chunk) if self.prefix_buf else chunk
        self.prefix_buf.clear()
        self._emit_with_midstream_scan(combined, push_fn)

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
    from core.utils.turn_guard import extract_text_tool_calls

    return bool(extract_text_tool_calls(content_arguments))


def _push_tts_middle(
    conn: Any, current_sentence_id: str, text: str, *, turn_ctx: Any = None
) -> None:
    get_lock = getattr(conn, "_get_turn_lock", None)
    is_cur = getattr(conn, "_is_turn_current", None)

    def _emit():
        if turn_ctx is not None and callable(is_cur) and not is_cur(turn_ctx):
            return
        if turn_ctx is not None:
            turn_ctx.pending_tool_answer = False
            turn_ctx.streamed_tts_text_len += len(text or "")
        conn.tts.tts_text_queue.put(
            TTSMessageDTO(
                sentence_id=current_sentence_id,
                sentence_type=SentenceType.MIDDLE,
                content_type=ContentType.TEXT,
                content_detail=text,
            )
        )

    if callable(get_lock):
        with get_lock():
            _emit()
    else:
        _emit()


def _extract_direct_answer_leak_text(conn: Any, tool_calls: List[Dict[str, Any]]) -> str:
    extract_da = getattr(conn, "_extract_direct_answer_response", None)
    if not callable(extract_da):
        return ""
    for tc in tool_calls or []:
        if tc.get("name") == "direct_answer":
            da_text = extract_da(tc.get("arguments", "{}"))
            if isinstance(da_text, str) and is_raw_tool_call_leak(da_text):
                return da_text
    return ""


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
    """拦截未走结构化 tool_calls、文本 <tool_call> 或 direct_answer.response 的畸形裸 JSON 泄漏（全深度生效）。"""
    from core.utils.turn_guard import extract_text_tool_calls

    tool_calls = list(stream.get("tool_calls_list") or [])
    if not tool_calls and stream.get("content_arguments"):
        text_calls = extract_text_tool_calls(stream["content_arguments"])
        if text_calls:
            tool_calls = text_calls
            stream["tool_calls_list"] = tool_calls
            stream["tool_call_flag"] = True

    extract_da = getattr(conn, "_extract_direct_answer_response", None)

    def _strip_leaking_direct_answers(calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not callable(extract_da):
            return calls
        return [
            tc
            for tc in calls
            if tc.get("name") != "direct_answer"
            or not is_raw_tool_call_leak(extract_da(tc.get("arguments", "{}")))
        ]

    has_real_structured = WriteGuard.has_real_tool_call(tool_calls)
    has_structured = bool(tool_calls)
    if has_real_structured:
        filtered = _strip_leaking_direct_answers(tool_calls)
        if len(filtered) != len(tool_calls):
            stream["tool_calls_list"] = filtered
        return stream

    da_leak_text = _extract_direct_answer_leak_text(conn, tool_calls)
    raw_text = "".join(stream.get("response_message") or [])
    if not raw_text and stream.get("content_arguments"):
        raw_text = stream["content_arguments"]
    if not raw_text and da_leak_text:
        raw_text = da_leak_text

    if bool(da_leak_text) or (not has_structured and is_raw_tool_call_leak(raw_text)):
        active_lang = _active_non_zh_lang(conn, turn_ctx=turn_ctx) or "zh"
        write_state = _derive_turn_write_state(turn_ctx)
        fallback = (
            get_translation_fail_reply(conn, active_lang, write_state=write_state)
            if write_state is not None
            else get_raw_tool_leak_reply(conn, turn_ctx=turn_ctx)
        )
        if allow_retry and write_state is None:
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
                is_cur = getattr(conn, "_is_turn_current", None)
                if retry_stream.get("aborted") or (
                    turn_ctx is not None and callable(is_cur) and not is_cur(turn_ctx)
                ):
                    return retry_stream
                retry_calls = list(retry_stream.get("tool_calls_list") or [])
                if not retry_calls and retry_stream.get("content_arguments"):
                    parsed_retry = extract_text_tool_calls(retry_stream["content_arguments"])
                    if parsed_retry:
                        retry_calls = parsed_retry
                        retry_stream["tool_calls_list"] = retry_calls
                        retry_stream["tool_call_flag"] = True
                retry_has_real = WriteGuard.has_real_tool_call(retry_calls)
                if retry_has_real:
                    filtered_retry = _strip_leaking_direct_answers(retry_calls)
                    if len(filtered_retry) != len(retry_calls):
                        retry_stream["tool_calls_list"] = filtered_retry
                    stream = retry_stream
                else:
                    retry_da_leak = _extract_direct_answer_leak_text(conn, retry_calls)
                    retry_text = "".join(retry_stream.get("response_message") or [])
                    if not retry_text and retry_stream.get("content_arguments"):
                        retry_text = retry_stream["content_arguments"]
                    if (bool(retry_calls) and not retry_da_leak) or (
                        not retry_calls
                        and retry_text.strip()
                        and not is_raw_tool_call_leak(retry_text)
                    ):
                        stream = retry_stream
                    else:
                        logger.bind(tag=tag).warning(
                            f"[RawToolLeakGuard] 重试仍未修复（{(retry_text or retry_da_leak)[:120]!r}），使用本地化兜底话术"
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
                f"[RawToolLeakGuard] 拦截裸 JSON 泄漏（allow_retry={allow_retry}, write_state={write_state}）: {raw_text[:160]!r}"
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
    write_state: Optional[str] = None,
    turn_ctx: Any = None,
) -> str:
    """拦截 ``Action.RESPONSE`` / ``Action.ERROR`` / 选单播报等直出旁路的中文泄漏。

    架构减法约束（B1）：
    - 中文 / ``auto`` 会话直接原样返回；
    - 写操作（``write_state is not None``）在非中文模式下严禁调用自由 LLM 翻译中文回执：
      ``STATE_UNKNOWN`` 或含中文文本直接返回确定性三态本地化兜底，已有非中文文本须通过三态一致性终检；
    - 只读查询（``write_state is None``）含中文时走 0-tools 翻译，失败返回本地化安全兜底。
    """
    active_lang = _active_non_zh_lang(conn, turn_ctx=turn_ctx)
    if not active_lang:
        return text
    if write_state is not None:
        return get_translation_fail_reply(conn, active_lang, write_state=write_state)
    if not text or not has_unwanted_chinese_for_language(text, active_lang):
        return text
    logger.bind(tag=tag).warning(
        f"[CJKGuard] 非中文模式({active_lang})只读直出文本含中文，触发 0-tools 翻译: {text[:160]!r}"
    )
    translated = translate_reply_to_target_language(conn, text, active_lang, logger, tag)
    if schedule_warmup:
        warm = getattr(conn, "_schedule_llm_prefix_warmup", None)
        if callable(warm):
            warm("post_translate")
    final_txt = validate_translated_reply_for_write_state(
        conn, translated, active_lang, write_state=None
    )
    if final_txt != translated:
        logger.bind(tag=tag).warning(
            f"[CJKGuard] 0-tools 翻译失败或仍有残余中文 (lang={active_lang})，改用安全兜底话术"
        )
    return final_txt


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
    """Layer 2 硬拦截：非中文会话 ``depth > 0`` 含中文工具结果回流时确保 0% 不合语种中文漏进 TTS，
    且对写操作轮次直接采用确定性三态本地化回复（禁止自由 LLM 翻译写回执）。
    """
    write_state = _derive_turn_write_state(turn_ctx)
    tool_calls = stream.get("tool_calls_list") or []
    if WriteGuard.has_real_tool_call(tool_calls):
        # 混发 direct_answer + 真实工具时，仍须清洗/拦截其中的 direct_answer 文本，防止中文旁路
        extract_da = getattr(conn, "_extract_direct_answer_response", None)
        is_cur = getattr(conn, "_is_turn_current", None)
        if callable(extract_da):
            for tc in tool_calls:
                if tc.get("name") == "direct_answer":
                    da_text = extract_da(tc.get("arguments", "{}"))
                    if isinstance(da_text, str) and (
                        has_unwanted_chinese_for_language(da_text, target_lang)
                        or write_state is not None
                    ):
                        safe_da = guard_direct_text_for_language(
                            conn,
                            da_text,
                            logger,
                            tag,
                            write_state=write_state,
                            turn_ctx=turn_ctx,
                        )
                        if turn_ctx is not None and callable(is_cur) and not is_cur(turn_ctx):
                            stream["aborted"] = True
                            return stream
                        tc["arguments"] = json.dumps(
                            {"response": safe_da}, ensure_ascii=False
                        )
        return stream

    from core.utils.turn_guard import extract_stream_candidate_text

    cand = extract_stream_candidate_text(stream, conn._extract_direct_answer_response)
    if not cand:
        return stream

    # 写操作轮次（Option A）：直接按三态输出确定性本地化文案，绝不信任自由 LLM 改写或翻译写回执。
    if write_state is not None:
        final_txt = get_translation_fail_reply(conn, target_lang, write_state=write_state)
        logger.bind(tag=tag).info(
            f"[CJKGuard] 写操作轮次({target_lang}, state={write_state})输出确定性本地化文案: {final_txt!r}"
        )
        stream = {
            "response_message": [final_txt],
            "tool_call_flag": False,
            "tool_calls_list": [],
            "content_arguments": "",
            "held_for_leak": False,
            "held_tail_text": "",
        }
        _push_tts_middle(conn, current_sentence_id, final_txt, turn_ctx=turn_ctx)
        return stream

    if has_unwanted_chinese_for_language(cand, target_lang):
        logger.bind(tag=tag).warning(
            f"[CJKGuard] 非中文模式({target_lang}) depth>0 只读回复仍含中文，触发 0-tools 翻译兜底: {cand[:160]!r}"
        )
        translated = translate_reply_to_target_language(conn, cand, target_lang, logger, tag)
        final_txt = validate_translated_reply_for_write_state(
            conn, translated, target_lang, write_state=None
        )
        if final_txt != translated:
            logger.bind(tag=tag).warning(
                f"[CJKGuard] 0-tools 翻译失败或仍有残余中文 (lang={target_lang})，改用本地化安全兜底"
            )

        stream = {
            "response_message": [final_txt],
            "tool_call_flag": False,
            "tool_calls_list": [],
            "content_arguments": "",
            "held_for_leak": False,
            "held_tail_text": "",
        }
        _push_tts_middle(conn, current_sentence_id, final_txt, turn_ctx=turn_ctx)
        warm = getattr(conn, "_schedule_llm_prefix_warmup", None)
        if callable(warm):
            warm("post_translate")
        return stream

    # 无不合语种中文：direct_answer 交由后续分支一次性推送 TTS（_da_sent=0），纯文本在此直推
    if not stream.get("tool_call_flag") and stream.get("response_message"):
        flush_txt = "".join(stream["response_message"]).strip()
        if flush_txt:
            _push_tts_middle(conn, current_sentence_id, flush_txt, turn_ctx=turn_ctx)
    return stream


_JSON_SIMPLE_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


def _decode_json_string_from(s: str, start: int) -> Tuple[str, int, bool]:
    """从紧邻开引号后的下标 ``start`` 开始增量解码 JSON 字符串。

    返回 ``(decoded_text, next_index, closed)``；遇到不完整转义或高代理对截断时安全停在之前。
    """
    n = len(s)
    i = start
    out: List[str] = []
    while i < n:
        ch = s[i]
        if ch == '"':
            return "".join(out), i + 1, True
        if ch == "\\":
            if i + 1 >= n:
                return "".join(out), i, False
            nxt = s[i + 1]
            if nxt in _JSON_SIMPLE_ESCAPES:
                out.append(_JSON_SIMPLE_ESCAPES[nxt])
                i += 2
                continue
            if nxt == "u":
                if i + 6 > n:
                    return "".join(out), i, False
                hex_part = s[i + 2 : i + 6]
                try:
                    code = int(hex_part, 16)
                except ValueError:
                    return "".join(out), i, False
                if 0xD800 <= code <= 0xDBFF:
                    if i + 12 > n:
                        return "".join(out), i, False
                    if s[i + 6 : i + 8] == "\\u":
                        try:
                            low = int(s[i + 8 : i + 12], 16)
                        except ValueError:
                            return "".join(out), i, False
                        if 0xDC00 <= low <= 0xDFFF:
                            cp = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                            out.append(chr(cp))
                            i += 12
                            continue
                    return "".join(out), i, False
                out.append(chr(code))
                i += 6
                continue
            out.append(nxt)
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out), i, False


def _skip_ws(s: str, i: int) -> int:
    n = len(s)
    while i < n and s[i] in " \t\r\n":
        i += 1
    return i


def _skip_json_value(s: str, i: int) -> Optional[int]:
    """跳过任意完整的 JSON 值（支持嵌套对象/数组与转义字符串），若尚未闭合则返回 None。"""
    n = len(s)
    i = _skip_ws(s, i)
    if i >= n:
        return None
    ch = s[i]
    if ch == '"':
        _, nxt, closed = _decode_json_string_from(s, i + 1)
        return nxt if closed else None
    if ch in "{[":
        depth = 0
        in_str = False
        esc = False
        while i < n:
            c = s[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c in "{[":
                    depth += 1
                elif c in "}]":
                    depth -= 1
                    if depth == 0:
                        return i + 1
            i += 1
        return None
    # 标量（数字 / true / false / null）直到分隔符
    while i < n and s[i] not in ",}] \t\r\n":
        i += 1
    return i if i < n else None


def _find_top_level_response_value_start(s: str) -> Optional[int]:
    """结构化定位顶层 JSON 对象中 ``"response"`` 字符串值的起始偏移（忽略嵌套对象内同名键）。"""
    n = len(s)
    i = _skip_ws(s, 0)
    if i >= n or s[i] != "{":
        return None
    i += 1
    while i < n:
        i = _skip_ws(s, i)
        if i >= n or s[i] == "}":
            return None
        if s[i] != '"':
            return None
        key, i, closed = _decode_json_string_from(s, i + 1)
        if not closed:
            return None
        i = _skip_ws(s, i)
        if i >= n or s[i] != ":":
            return None
        i = _skip_ws(s, i + 1)
        if i >= n:
            return None
        if key == "response":
            return (i + 1) if s[i] == '"' else None
        nxt = _skip_json_value(s, i)
        if nxt is None:
            return None
        i = _skip_ws(s, nxt)
        if i >= n:
            return None
        if s[i] == ",":
            i += 1
            continue
        return None
    return None


def extract_direct_answer_response(arguments_str: Optional[str]) -> str:
    """从 direct_answer 参数中提取顶层 response 值（结构化定位顶层键 + 增量 JSON 转义解码，
    绝不误提取嵌套对象内的 response 字段，任意切分点偏移与最终 json.loads 逐字符一致）。
    """
    if not arguments_str or not isinstance(arguments_str, str):
        return ""
    try:
        data = json.loads(arguments_str)
        if isinstance(data, dict) and "response" in data:
            val = data["response"]
            return val if isinstance(val, str) else ""
    except (json.JSONDecodeError, TypeError):
        pass

    val_start = _find_top_level_response_value_start(arguments_str)
    if val_start is None:
        return ""
    decoded, _, _ = _decode_json_string_from(arguments_str, val_start)
    return decoded


def consume_llm_stream(
    conn: Any,
    llm_responses: Any,
    functions: Any,
    current_sentence_id: str,
    turn_ctx: Any = None,
    *,
    guard_raw_tool_leak: bool = False,
) -> Dict[str, Any]:
    """消费 LLM 流式响应，返回状态 dict（普通文本 0 延迟直推，流首/流中裸 JSON 自动挂起）。"""
    response_message: List[str] = []
    tool_call_flag = False
    tool_calls_list: List[Dict[str, Any]] = []
    content_arguments = ""
    emotion_flag = True
    hold_tts = bool(
        turn_ctx is not None
        and (turn_ctx.hold_tts_for_write_guard or turn_ctx.hold_tts_for_cjk_guard)
    )
    leak_tracker = StreamLeakTracker(
        active=bool(
            guard_raw_tool_leak
            and not hold_tts
            and conn.intent_type == "function_call"
        )
    )
    aborted = False

    def _push_tts(text_chunk: str) -> None:
        nonlocal aborted
        with conn._get_turn_lock():
            if turn_ctx is not None and not conn._is_turn_current(turn_ctx):
                aborted = True
                return
            if turn_ctx is not None:
                turn_ctx.pending_tool_answer = False
                turn_ctx.streamed_tts_text_len += len(text_chunk)
            conn.tts.tts_text_queue.put(
                TTSMessageDTO(
                    sentence_id=current_sentence_id,
                    sentence_type=SentenceType.MIDDLE,
                    content_type=ContentType.TEXT,
                    content_detail=text_chunk,
                )
            )

    for response in llm_responses:
        if conn.client_abort or (turn_ctx is not None and not conn._is_turn_current(turn_ctx)):
            aborted = True
            break
        if conn.intent_type == "function_call" and functions is not None:
            content, tools_call = response
            if "content" in response:
                content = response["content"]
                tools_call = None
            if content is not None and len(content) > 0:
                content_arguments += content

            if not tool_call_flag and content_arguments.lstrip().lower().startswith("<tool_call>"):
                tool_call_flag = True

            if tools_call is not None and len(tools_call) > 0:
                tool_call_flag = True
                conn._merge_tool_calls(tool_calls_list, tools_call)

            _DA_STREAM_BUFFER = 5
            if not hold_tts:
                for tc in tool_calls_list:
                    if tc["name"] == "direct_answer" and tc.get("arguments"):
                        da_text = conn._extract_direct_answer_response(tc["arguments"])
                        sent_len = tc.get("_da_sent", 0)
                        if da_text and len(da_text) > sent_len:
                            safe_end = max(sent_len, len(da_text) - _DA_STREAM_BUFFER)
                            if safe_end > sent_len:
                                prefix_window = da_text[:safe_end]
                                if leak_tracker.active and (
                                    is_potential_raw_tool_call_prefix(da_text)
                                    or _MID_STREAM_TRIGGER_RE.search(da_text)
                                    or _TRAILING_PARTIAL_TAG_RE.search(prefix_window)
                                ):
                                    continue
                                new_part = da_text[sent_len:safe_end]
                                if new_part:
                                    tc["_da_sent"] = safe_end
                                    _push_tts(new_part)
                                    if aborted:
                                        break
                if aborted:
                    break
        else:
            content = response

        if (
            emotion_flag
            and content is not None
            and content.strip()
            and not leak_tracker.should_suppress_emotion(content_arguments)
        ):
            if (conn.features or {}).get("emoji", True):
                asyncio.run_coroutine_threadsafe(textUtils.get_emotion(conn, content), conn.loop)
            emotion_flag = False

        if content is not None and len(content) > 0 and not tool_call_flag:
            response_message.append(content)
            if hold_tts:
                if turn_ctx is not None:
                    turn_ctx.pending_tool_answer = False
            else:
                leak_tracker.feed(content, content_arguments, _push_tts)
                if aborted:
                    break
    if aborted:
        return {
            "response_message": [],
            "tool_call_flag": False,
            "tool_calls_list": [],
            "content_arguments": "",
            "held_for_leak": False,
            "held_tail_text": "",
            "aborted": True,
        }
    return {
        "response_message": response_message,
        "tool_call_flag": tool_call_flag,
        "tool_calls_list": tool_calls_list,
        "content_arguments": content_arguments,
        "held_for_leak": (leak_tracker.is_holding and not tool_call_flag),
        "held_tail_text": leak_tracker.get_held_text(),
        "aborted": False,
    }


def run_llm_stream_with_overflow_retry(
    conn: Any,
    messages: list,
    functions: Any,
    current_sentence_id: str,
    depth: int,
    logger: Any,
    tag: str,
    turn_ctx: Any = None,
    *,
    guard_raw_tool_leak: bool = False,
) -> Optional[Dict[str, Any]]:
    """调 LLM 并消费流；遇 input_too_long 确定性裁剪后重试一次。"""
    from core.utils.turn_guard import get_turn_exception_fallback

    try:
        llm_responses = conn._invoke_llm(messages, functions)
        return conn._consume_llm_stream(
            llm_responses,
            functions,
            current_sentence_id,
            turn_ctx=turn_ctx,
            guard_raw_tool_leak=guard_raw_tool_leak,
        )
    except Exception as e:
        err = str(e)
        if "input_too_long" not in err:
            raise
        logger.bind(tag=tag).warning(f"上下文超限: {err}；裁剪上下文后重试一次")
        pruned = conn._prune_messages_for_overflow_retry(messages)
        try:
            llm_responses = conn._invoke_llm(pruned, functions)
            return conn._consume_llm_stream(
                llm_responses,
                functions,
                current_sentence_id,
                turn_ctx=turn_ctx,
                guard_raw_tool_leak=guard_raw_tool_leak,
            )
        except Exception as e2:
            logger.bind(tag=tag).warning(
                f"上下文超限: 裁剪重试仍失败（{e2}），清空会话上下文并播报兜底话术"
            )
            conn._clear_dialogue_context(turn_ctx=turn_ctx)
            reply = get_turn_exception_fallback(
                conn,
                turn_ctx,
                conn._get_bilingual_controller().get_llm_context_overflow_reply(),
            )
            if reply:
                conn._speak_llm_fallback(
                    reply,
                    current_sentence_id,
                    close_previous=(depth == 0),
                    turn_ctx=turn_ctx,
                )
            return None
