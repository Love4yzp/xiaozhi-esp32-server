# -*- coding: utf-8 -*-
"""每轮对话局部状态（TurnContext）与 WriteGuard 流式拦截辅助。

解决 5 线程 executor 下语音轮次与 ui_select 并发共享 ConnectionHandler 字段
（_hold_tts_for_write_guard / _turn_write_* 等）造成的互踩问题，并集中拦截：
- 文本 ``<tool_call>`` 绕过护栏；
- ``direct_answer`` 与真实工具混发导致的未验证成功播报；
- ``executed="unknown"`` 状态被谎称为成功或提示直接重试。
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from core.providers.tts.dto.dto import ContentType, SentenceType, TTSMessageDTO
from core.utils.util import extract_json_from_string
from core.utils.write_guard import (
    STATE_CONFIRMED_NOT_EXECUTED,
    STATE_CONFIRMED_SUCCESS,
    STATE_UNKNOWN,
    WriteGuard,
)

_TEXT_TOOL_CALL_TAG_RE = re.compile(
    r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL | re.IGNORECASE
)


@dataclass
class TurnContext:
    """单轮对话的独立状态容器（严禁跨线程/跨轮次共享）。"""

    turn_gen: int
    sentence_id: str
    hold_tts_for_write_guard: bool = False
    hold_tts_for_cjk_guard: bool = False
    turn_cjk_tool_result: bool = False
    pending_tool_answer: bool = False
    turn_tts_closed: bool = False
    last_tool_result_text: Optional[str] = None
    write_intent: bool = False
    write_tool_succeeded: bool = False
    write_tool_failed: bool = False
    write_tool_unknown: bool = False

    def record_write_result(self, state: str) -> None:
        """按严格优先级累加多工具批次中各写工具的执行状态。"""
        if state == STATE_UNKNOWN:
            self.write_tool_unknown = True
        elif state == STATE_CONFIRMED_NOT_EXECUTED:
            self.write_tool_failed = True
        elif state == STATE_CONFIRMED_SUCCESS:
            self.write_tool_succeeded = True

    @property
    def has_non_success_write(self) -> bool:
        return self.write_tool_unknown or self.write_tool_failed


def extract_text_tool_calls(content_arguments: Optional[str]) -> List[Dict[str, Any]]:
    """从文本 ``<tool_call>`` 块中解析结构化工具调用列表。"""
    if not content_arguments or "<tool_call>" not in content_arguments.lower():
        return []
    parsed_calls: List[Dict[str, Any]] = []
    for m in _TEXT_TOOL_CALL_TAG_RE.finditer(content_arguments):
        body = (m.group(1) or "").strip()
        json_str = extract_json_from_string(body) or body
        try:
            obj = json.loads(json_str)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"]:
            raw_args = obj.get("arguments", {})
            args_str = (
                raw_args
                if isinstance(raw_args, str)
                else json.dumps(raw_args, ensure_ascii=False)
            )
            parsed_calls.append(
                {
                    "id": str(obj.get("id") or uuid.uuid4().hex),
                    "name": obj["name"],
                    "arguments": args_str,
                }
            )
    return parsed_calls


def extract_stream_candidate_text(
    stream: Dict[str, Any], extract_da_fn: Callable[[str], str]
) -> str:
    """提取流式结果中面向用户的候选回复文本（direct_answer + 纯文本 + 文本 tool_call）。"""
    parts: List[str] = [
        extract_da_fn(tc.get("arguments", "{}")) or ""
        for tc in (stream.get("tool_calls_list") or [])
        if tc.get("name") == "direct_answer"
    ]
    if stream.get("response_message"):
        parts.append("".join(stream["response_message"]))

    content_arguments = stream.get("content_arguments") or ""
    if content_arguments and "<tool_call>" in content_arguments.lower():
        for tc in extract_text_tool_calls(content_arguments):
            if tc.get("name") == "direct_answer":
                parts.append(extract_da_fn(tc.get("arguments", "{}")) or "")
        # 若 <tool_call> 为非 JSON 残缺文本，去掉标签后也纳入检测，防文本绕过
        cleaned_outside = _TEXT_TOOL_CALL_TAG_RE.sub(
            lambda m: "" if (extract_json_from_string(m.group(1) or "") is not None) else (m.group(1) or ""),
            content_arguments,
        ).strip()
        if cleaned_outside:
            parts.append(cleaned_outside)

    return "".join(parts).strip()


def build_tool_fallback_response(
    raw_result_text: Optional[str], default_error_reply: str
) -> str:
    """工具跑完没有结论时的播报文本：优先复用最后一次工具返回的自然语言字段。"""
    if raw_result_text:
        for candidate in (raw_result_text, extract_json_from_string(raw_result_text)):
            if not isinstance(candidate, str):
                continue
            try:
                parsed = json.loads(candidate)
            except (ValueError, TypeError):
                continue
            if not isinstance(parsed, dict):
                continue
            for key in ("say", "message", "msg", "text"):
                value = parsed.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    return default_error_reply


def record_direct_answer_dialogue(
    dialogue: Any,
    message_cls: Any,
    text: str,
    call_id: Optional[str] = None,
    *,
    tool_content: str = "已直接回复",
) -> None:
    """以 (assistant(tool_calls), tool) 同构形态写入 direct_answer 历史。"""
    da_call_id = call_id or f"da_{uuid.uuid4().hex[:12]}"
    dialogue.put(
        message_cls(
            role="assistant",
            tool_calls=[
                {
                    "id": da_call_id,
                    "type": "function",
                    "index": 0,
                    "function": {
                        "name": "direct_answer",
                        "arguments": json.dumps({"response": text}, ensure_ascii=False),
                    },
                }
            ],
        )
    )
    dialogue.put(
        message_cls(role="tool", tool_call_id=da_call_id, content=tool_content)
    )


def apply_write_guard(
    conn: Any,
    turn_ctx: TurnContext,
    write_guard: WriteGuard,
    stream: Dict[str, Any],
    messages_for_llm: list,
    functions: list,
    current_sentence_id: str,
    depth: int,
    logger: Any,
    tag: str,
    *,
    suppress_flush: bool = False,
) -> Dict[str, Any]:
    """检验写意图轮次或写工具失败/未知回流时的虚假完成宣称与绕过行为。"""
    extract_da = conn._extract_direct_answer_response
    tool_calls = list(stream.get("tool_calls_list") or [])
    content_arguments = stream.get("content_arguments") or ""

    # 1) 归一文本 <tool_call>：若模型把 direct_answer 或真实工具塞在文本标签里，先提取检查
    if not tool_calls and content_arguments and "<tool_call>" in content_arguments.lower():
        text_calls = extract_text_tool_calls(content_arguments)
        if text_calls:
            tool_calls = text_calls
            stream["tool_calls_list"] = tool_calls
            stream["tool_call_flag"] = True

    has_real_tool = write_guard.has_real_tool_call(tool_calls)
    direct_calls = [tc for tc in tool_calls if tc.get("name") == "direct_answer"]
    cand = extract_stream_candidate_text(stream, extract_da)

    def _is_blocked_text(text: str) -> bool:
        if not text:
            return False
        if write_guard.is_false_write_claim(text):
            return True
        if depth > 0 and turn_ctx.write_tool_unknown:
            return write_guard.suggests_retry_or_not_executed(text)
        return False

    # 2) direct_answer + 真实工具混发：禁止未验证的 direct_answer 在写工具执行前抢先宣称成功
    if has_real_tool and direct_calls:
        unsafe_da = any(
            _is_blocked_text(extract_da(tc.get("arguments", "{}")) or "")
            for tc in direct_calls
        )
        if unsafe_da:
            logger.bind(tag=tag).warning(
                "[WriteGuard] 拦截 direct_answer 与真实工具混发中的未验证写成功宣称"
            )
            stream["tool_calls_list"] = [
                tc for tc in tool_calls if tc.get("name") != "direct_answer"
            ]
            stream["response_message"] = []
            # 若写工具本轮已处于 unknown/failed，同时移除残留纯文本避免泄漏
            cand = ""

    # 3) 无真实工具调用时，检查候选文本（含 direct_answer / 纯文本 / 文本 <tool_call>）
    elif not has_real_tool and _is_blocked_text(cand):
        if depth > 0 and turn_ctx.write_tool_unknown:
            logger.bind(tag=tag).warning(
                f"[WriteGuard] 写工具执行状态未知，拦截模型误导性回复: {cand!r}"
            )
            stream["tool_calls_list"] = []
            stream["tool_call_flag"] = False
            stream["response_message"] = [write_guard.unknown_write_reply]
        elif depth > 0 and turn_ctx.write_tool_failed:
            logger.bind(tag=tag).warning(
                f"[WriteGuard] 写工具未执行成功，拦截模型虚假成功回复: {cand!r}"
            )
            stream["tool_calls_list"] = []
            stream["tool_call_flag"] = False
            stream["response_message"] = [write_guard.failed_write_reply]
        else:
            logger.bind(tag=tag).warning(
                f"[WriteGuard] 拦截未调工具却谎称写操作完成: {cand!r}，强制重调 LLM"
            )
            retry_msgs = list(messages_for_llm) + [
                write_guard.build_retry_system_message(
                    functions,
                    language=getattr(conn, "session_language", None)
                    or write_guard.language,
                )
            ]
            turn_ctx.hold_tts_for_write_guard = True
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
                logger.bind(tag=tag).error(f"[WriteGuard] 重试失败: {retry_err}")
                retry_stream = None
            finally:
                turn_ctx.hold_tts_for_write_guard = False

            if retry_stream is not None:
                from core.utils.output_guards import apply_raw_tool_leak_guard

                # Major 2.3：WriteGuard 重试路径产出同样必须经过 RawToolLeakGuard 检查
                retry_stream = apply_raw_tool_leak_guard(
                    conn,
                    retry_stream,
                    retry_msgs,
                    functions,
                    current_sentence_id,
                    depth,
                    logger,
                    tag,
                    hold_tts_for_guard=True,
                    allow_retry=False,
                    turn_ctx=turn_ctx,
                )
                stream = retry_stream
                retry_calls = list(stream.get("tool_calls_list") or [])
                if not retry_calls and stream.get("content_arguments"):
                    parsed_retry = extract_text_tool_calls(stream["content_arguments"])
                    if parsed_retry:
                        retry_calls = parsed_retry
                        stream["tool_calls_list"] = retry_calls
                        stream["tool_call_flag"] = True
                if write_guard.has_real_tool_call(retry_calls):
                    # 重试后同样剥离混发的危险 direct_answer
                    retry_das = [
                        tc for tc in retry_calls if tc.get("name") == "direct_answer"
                    ]
                    if retry_das and any(
                        _is_blocked_text(extract_da(tc.get("arguments", "{}")) or "")
                        for tc in retry_das
                    ):
                        stream["tool_calls_list"] = [
                            tc for tc in retry_calls if tc.get("name") != "direct_answer"
                        ]
                        stream["response_message"] = []
                else:
                    cand2 = extract_stream_candidate_text(stream, extract_da)
                    if cand2 and _is_blocked_text(cand2):
                        logger.bind(tag=tag).warning(
                            f"[WriteGuard] 重试仍谎称成功，改写安全兜底话术: {cand2!r}"
                        )
                        stream["tool_calls_list"] = []
                        stream["tool_call_flag"] = False
                        stream["response_message"] = [write_guard.fallback_reply]
            else:
                stream["tool_calls_list"] = []
                stream["tool_call_flag"] = False
                stream["response_message"] = [write_guard.fallback_reply]

    # 4) WriteGuard 期间被暂缓的纯文本回复在此一次性推送 TTS（CJK 护栏武装时交由其统一推送）
    if not suppress_flush and not stream.get("tool_call_flag") and stream.get("response_message"):
        flush_txt = "".join(stream["response_message"]).strip()
        if flush_txt:
            turn_ctx.pending_tool_answer = False
            conn.tts.tts_text_queue.put(
                TTSMessageDTO(
                    sentence_id=current_sentence_id,
                    sentence_type=SentenceType.MIDDLE,
                    content_type=ContentType.TEXT,
                    content_detail=flush_txt,
                )
            )
    return stream
