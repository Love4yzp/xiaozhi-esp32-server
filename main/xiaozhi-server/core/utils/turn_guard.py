# -*- coding: utf-8 -*-
"""每轮对话局部状态（TurnContext）与 WriteGuard 流式拦截辅助。

解决 5 线程 executor 下语音轮次与 ui_select 并发共享 ConnectionHandler 字段造成的互踩问题，并集中拦截：
- 仅严格闭合的纯 ``<tool_call>...</tool_call>`` 包络允许进入可执行工具调用（正文引用/未闭合标签绝不执行）；
- ``direct_answer`` 与真实工具混发导致的未验证成功播报；
- ``executed="unknown"`` 状态下在派发层直接阻断模型递归重复调用写工具，且拦截谎称成功/诱导重试；
- ``clarification_only`` 澄清态禁止模型自行猜参调用写工具；
- 多工具混批（部分成功 + 部分失败/未知）返回部分成功提示，严禁整批重放。
"""

from __future__ import annotations

import json
import math
import re
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from core.providers.tts.dto.dto import ContentType, SentenceType, TTSMessageDTO
from core.utils.ui_selector import format_tool_exec_reply
from core.utils.util import extract_json_from_string
from plugins_func.register import Action, ActionResponse
from core.utils.write_guard import (
    DEFAULT_CLARIFICATION_REPLY,
    STATE_CONFIRMED_NOT_EXECUTED,
    STATE_CONFIRMED_SUCCESS,
    STATE_UNKNOWN,
    WriteGuard,
)

# 仅用于严格可执行解析：必须有显式闭合标签 </tool_call>
_STRICT_CLOSED_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE
)
# 仅用于文本声明检测（不用于授权执行）
_INSPECT_TOOL_CALL_TAG_RE = re.compile(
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
    clarification_only: bool = False
    streamed_tts_text_len: int = 0
    session_language: Optional[str] = None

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

    @property
    def has_partial_write_outcome(self) -> bool:
        return self.write_tool_succeeded and self.has_non_success_write

    @property
    def writes_blocked(self) -> bool:
        """任一受限态（unknown / clarification_only / partial_write）均禁止继续派发任何非只读工具。"""
        return (
            self.write_tool_unknown
            or self.clarification_only
            or self.has_partial_write_outcome
        )


def _has_non_finite_float(obj: Any) -> bool:
    """递归检测 JSON 对象中是否包含 NaN/Infinity（包括 1e999 溢出产生的 inf）。"""
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(_has_non_finite_float(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_non_finite_float(v) for v in obj)
    return False


def extract_text_tool_calls(content_arguments: Optional[str]) -> List[Dict[str, Any]]:
    """严格从纯 ``<tool_call>...</tool_call>`` 包络解析可执行工具调用列表。

    安全红线：
    - 整段去首尾空白后必须仅由一个或多个完整闭合的 ``<tool_call>...</tool_call>`` 块组成；
    - 正文说明中夹带的示例或未闭合标签一律返回空列表；
    - 每个调用块必须显式含非空 ``name`` 与显式 ``arguments``（禁止省略自动补 ``{}``）且不含非有限浮点。
    """
    if not content_arguments or not isinstance(content_arguments, str):
        return []
    stripped = content_arguments.strip()
    if not stripped.lower().startswith("<tool_call>"):
        return []
    matches = list(_STRICT_CLOSED_TOOL_CALL_RE.finditer(stripped))
    if not matches:
        return []
    # 剥离所有严格闭合块后不得残留任何非空白正文
    residual = _STRICT_CLOSED_TOOL_CALL_RE.sub("", stripped).strip()
    if residual:
        return []

    parsed_calls: List[Dict[str, Any]] = []
    for m in matches:
        body = (m.group(1) or "").strip()
        try:
            obj = json.loads(body, parse_constant=_reject_non_finite_json)
        except Exception:
            return []
        if (
            not isinstance(obj, dict)
            or not isinstance(obj.get("name"), str)
            or not obj["name"].strip()
            or "arguments" not in obj
            or _has_non_finite_float(obj)
        ):
            return []
        raw_args = obj["arguments"]
        if isinstance(raw_args, dict):
            args_str = json.dumps(raw_args, ensure_ascii=False)
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                parsed_arg_obj = json.loads(raw_args, parse_constant=_reject_non_finite_json)
            except Exception:
                return []
            if not isinstance(parsed_arg_obj, dict) or _has_non_finite_float(parsed_arg_obj):
                return []
            args_str = raw_args
        else:
            return []
        parsed_calls.append(
            {
                "id": str(obj.get("id") or uuid.uuid4().hex),
                "name": obj["name"].strip(),
                "arguments": args_str,
            }
        )
    return parsed_calls


def extract_stream_candidate_text(
    stream: Dict[str, Any], extract_da_fn: Callable[[str], str]
) -> str:
    """提取流式结果中面向用户的候选回复文本（仅用于检测，不授权执行）。"""
    parts: List[str] = []
    for tc in stream.get("tool_calls_list") or []:
        if tc.get("name") == "direct_answer":
            val = extract_da_fn(tc.get("arguments", "{}"))
            if isinstance(val, str) and val:
                parts.append(val)
    if stream.get("response_message"):
        parts.append("".join(str(x) for x in stream["response_message"] if isinstance(x, str)))

    content_arguments = stream.get("content_arguments") or ""
    if content_arguments and "<tool_call>" in content_arguments.lower():
        for tc in extract_text_tool_calls(content_arguments):
            if tc.get("name") == "direct_answer":
                val = extract_da_fn(tc.get("arguments", "{}"))
                if isinstance(val, str) and val:
                    parts.append(val)
        cleaned_outside = _INSPECT_TOOL_CALL_TAG_RE.sub(
            lambda m: "" if (extract_json_from_string(m.group(1) or "") is not None) else (m.group(1) or ""),
            content_arguments,
        ).strip()
        if cleaned_outside:
            parts.append(cleaned_outside)

    return "".join(parts).strip()


def build_tool_fallback_response(
    raw_result_text: Optional[str],
    default_error_reply: str,
    *,
    turn_ctx: Optional[TurnContext] = None,
    write_guard: Optional[WriteGuard] = None,
) -> str:
    """工具跑完没有结论时的播报文本：优先复用符合当前写执行状态的自然语言字段。"""
    wg = write_guard or WriteGuard()
    turn_lang = turn_ctx.session_language if turn_ctx is not None else None
    if turn_ctx is not None and turn_ctx.has_partial_write_outcome:
        return wg.get_partial_write_reply(turn_lang)

    raw_say = None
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
                    raw_say = value.strip()
                    break
            if raw_say:
                break

    if turn_ctx is not None and turn_ctx.write_tool_unknown:
        return wg.get_unknown_write_reply(turn_lang)

    if turn_ctx is not None and turn_ctx.write_tool_failed:
        if raw_say and not wg.is_false_write_claim(raw_say):
            return raw_say
        return wg.get_failed_write_reply(turn_lang)

    if turn_ctx is not None and turn_ctx.write_tool_succeeded:
        if raw_say and not wg.suggests_retry_or_not_executed(raw_say):
            return raw_say
        return wg.get_translation_fail_fallback(
            turn_lang, write_state=STATE_CONFIRMED_SUCCESS
        )

    return raw_say or default_error_reply


def get_turn_exception_fallback(
    conn: Any,
    turn_ctx: Optional[TurnContext],
    default_reply: str,
) -> str:
    """统一按 TurnContext 已累计写操作三态解析异常/溢出兜底文案（绝不给已提交/未知/部分写返回诱导重试的通用错语）。"""
    if turn_ctx is None:
        return default_reply
    get_wg = getattr(conn, "_get_write_guard", None)
    wg = get_wg() if callable(get_wg) else WriteGuard()
    turn_lang = turn_ctx.session_language or getattr(conn, "session_language", None) or wg.language
    if turn_ctx.has_partial_write_outcome:
        return wg.get_partial_write_reply(turn_lang)
    if turn_ctx.write_tool_unknown:
        return wg.get_unknown_write_reply(turn_lang)
    if turn_ctx.write_tool_failed:
        return wg.get_failed_write_reply(turn_lang)
    if turn_ctx.write_tool_succeeded:
        return wg.get_translation_fail_fallback(
            turn_lang, write_state=STATE_CONFIRMED_SUCCESS
        )
    return default_reply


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


def _strip_blocked_write_calls(
    conn: Any, write_guard: WriteGuard, tool_calls: List[Dict[str, Any]]
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """拆分工具调用列表为 (严格只读保留调用, 被拦截的写/不确定工具调用)。"""
    kept: List[Dict[str, Any]] = []
    blocked_writes: List[Dict[str, Any]] = []
    get_ann = getattr(conn, "_get_tool_annotations", None)
    get_orig = getattr(conn, "_get_original_tool_name", None)
    for tc in tool_calls:
        tname = tc.get("name") or ""
        if tname == "direct_answer":
            kept.append(tc)
            continue
        ann = get_ann(tname) if callable(get_ann) else None
        orig = get_orig(tname) if callable(get_orig) else None
        if write_guard.is_strictly_read_only_tool(
            tname, annotations=ann, original_name=orig
        ):
            kept.append(tc)
        else:
            blocked_writes.append(tc)
    return kept, blocked_writes


def _fallback_for_turn_state(
    turn_ctx: TurnContext, write_guard: WriteGuard, depth: int
) -> str:
    lang = turn_ctx.session_language or write_guard.language
    if turn_ctx.clarification_only:
        return write_guard.get_clarification_reply(lang)
    if depth > 0 and turn_ctx.has_partial_write_outcome:
        return write_guard.get_partial_write_reply(lang)
    if depth > 0 and turn_ctx.write_tool_unknown:
        return write_guard.get_unknown_write_reply(lang)
    if depth > 0 and turn_ctx.write_tool_failed:
        return write_guard.get_failed_write_reply(lang)
    return write_guard.get_fallback_reply(lang)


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
    """检验写意图轮次、澄清态或写工具失败/未知/部分成功回流时的虚假宣称与非法写重派发。"""
    extract_da = conn._extract_direct_answer_response
    tool_calls = list(stream.get("tool_calls_list") or [])
    content_arguments = stream.get("content_arguments") or ""

    # 1) 仅当整段为严格闭合的纯 <tool_call>...</tool_call> 包络时归一提取
    if not tool_calls and content_arguments:
        text_calls = extract_text_tool_calls(content_arguments)
        if text_calls:
            tool_calls = text_calls
            stream["tool_calls_list"] = tool_calls
            stream["tool_call_flag"] = True

    # 2) 统一硬派发门禁：unknown / clarification_only / partial_write 严禁继续派发任何非只读工具
    replaced_with_fallback = False
    if turn_ctx.writes_blocked and tool_calls:
        kept, blocked_writes = _strip_blocked_write_calls(conn, write_guard, tool_calls)
        if blocked_writes:
            reason = (
                "unknown_write_state"
                if turn_ctx.write_tool_unknown
                else ("partial_write_state" if turn_ctx.has_partial_write_outcome else "clarification_only")
            )
            logger.bind(tag=tag).warning(
                f"[WriteGuard] {reason} 硬阻断模型非只读工具调用: {[c.get('name') for c in blocked_writes]}"
            )
            tool_calls = kept
            stream["tool_calls_list"] = tool_calls
            if not tool_calls:
                fallback = _fallback_for_turn_state(turn_ctx, write_guard, depth)
                stream["tool_call_flag"] = False
                stream["response_message"] = [fallback]
                replaced_with_fallback = True

    has_real_tool = write_guard.has_real_tool_call(tool_calls)
    direct_calls = [tc for tc in tool_calls if tc.get("name") == "direct_answer"]
    cand = "" if replaced_with_fallback else extract_stream_candidate_text(stream, extract_da)

    # 2.5) depth > 0 且存在未知写状态时：
    #      - 无只读工具：直接输出确定性核对文案；
    #      - 有只读工具且伴随 direct_answer：无条件剥离伴随 direct_answer，防止小模型一边查一边谎称「出库完成了。」
    if not replaced_with_fallback and depth > 0 and turn_ctx.write_tool_unknown:
        if not has_real_tool:
            fallback = _fallback_for_turn_state(turn_ctx, write_guard, depth)
            stream["tool_calls_list"] = []
            stream["tool_call_flag"] = False
            stream["response_message"] = [fallback]
            replaced_with_fallback = True
            cand = ""
        elif direct_calls:
            logger.bind(tag=tag).warning(
                "[WriteGuard] unknown 写状态下无条件剥离伴随只读工具的 direct_answer"
            )
            tool_calls = [tc for tc in tool_calls if tc.get("name") != "direct_answer"]
            stream["tool_calls_list"] = tool_calls
            stream["response_message"] = []
            direct_calls = []
            cand = ""

    def _is_blocked_text(text: str) -> bool:
        if not text:
            return False
        if write_guard.is_false_write_claim(text):
            return True
        if depth > 0 and turn_ctx.write_tool_unknown:
            return write_guard.suggests_retry_or_not_executed(text)
        return False

    # 3) direct_answer + 真实工具混发：禁止未验证的 direct_answer 在写工具执行前抢先宣称成功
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
            cand = ""

    # 4) 无真实工具调用时，检查候选文本（含 direct_answer / 纯文本 / 文本 <tool_call>）
    elif not replaced_with_fallback and not has_real_tool and _is_blocked_text(cand):
        if turn_ctx.clarification_only or (depth > 0 and (turn_ctx.write_tool_unknown or turn_ctx.write_tool_failed)):
            fallback = _fallback_for_turn_state(turn_ctx, write_guard, depth)
            logger.bind(tag=tag).warning(
                f"[WriteGuard] 拦截与当前执行态不符的回复 ({cand!r}) -> {fallback!r}"
            )
            stream["tool_calls_list"] = []
            stream["tool_call_flag"] = False
            stream["response_message"] = [fallback]
        else:
            logger.bind(tag=tag).warning(
                f"[WriteGuard] 拦截未调工具却谎称写操作完成: {cand!r}，强制重调 LLM"
            )
            turn_lang = (
                turn_ctx.session_language
                or getattr(conn, "session_language", None)
                or write_guard.language
            )
            retry_msgs = list(messages_for_llm) + [
                write_guard.build_retry_system_message(functions, language=turn_lang)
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
                if retry_stream.get("aborted") or not conn._is_turn_current(turn_ctx):
                    return retry_stream
                from core.utils.output_guards import apply_raw_tool_leak_guard

                # WriteGuard 重试路径产出同样必须经过 RawToolLeakGuard 检查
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
                        stream["response_message"] = [write_guard.get_fallback_reply(turn_lang)]
            else:
                stream["tool_calls_list"] = []
                stream["tool_call_flag"] = False
                stream["response_message"] = [write_guard.get_fallback_reply(turn_lang)]

    # 5) WriteGuard 期间被暂缓的纯文本回复在统一轮次锁内二次核验归属后一次性推送 TTS（CJK 护栏武装时交由其统一推送）
    if not suppress_flush and not stream.get("tool_call_flag") and stream.get("response_message"):
        flush_txt = "".join(stream["response_message"]).strip()
        if flush_txt:
            get_lock = getattr(conn, "_get_turn_lock", None)
            is_cur = getattr(conn, "_is_turn_current", None)
            if callable(get_lock):
                with get_lock():
                    if callable(is_cur) and not is_cur(turn_ctx):
                        return stream
                    turn_ctx.pending_tool_answer = False
                    turn_ctx.streamed_tts_text_len += len(flush_txt)
                    conn.tts.tts_text_queue.put(
                        TTSMessageDTO(
                            sentence_id=current_sentence_id,
                            sentence_type=SentenceType.MIDDLE,
                            content_type=ContentType.TEXT,
                            content_detail=flush_txt,
                        )
                    )
            else:
                if callable(is_cur) and not is_cur(turn_ctx):
                    return stream
                turn_ctx.pending_tool_answer = False
                turn_ctx.streamed_tts_text_len += len(flush_txt)
                conn.tts.tts_text_queue.put(
                    TTSMessageDTO(
                        sentence_id=current_sentence_id,
                        sentence_type=SentenceType.MIDDLE,
                        content_type=ContentType.TEXT,
                        content_detail=flush_txt,
                    )
                )
    return stream


def _reject_non_finite_json(constant: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {constant}")


def filter_and_validate_tool_batch(
    conn: Any,
    turn_ctx: TurnContext,
    write_guard: WriteGuard,
    tool_calls_list: List[Dict[str, Any]],
    logger: Any,
    tag: str,
) -> tuple[Optional[List[tuple[Dict[str, Any], Dict[str, Any]]]], Optional[str]]:
    """派发前统一拦截受限写调用并一次性严格校验全批参数 JSON。

    返回 ``(validated_calls, fallback_text)``：
    - 全部非只读调用被拦截且无剩余只读工具 -> ``([], fallback_text)``；
    - 任意调用参数缺失/为空串/非法 JSON/含 NaN/Infinity/非对象 -> ``(None, None)``（中止整批派发）；
    - 校验通过 -> ``([(tool_call_data, parsed_args), ...], None)``。
    """
    calls = list(tool_calls_list)
    if turn_ctx.writes_blocked:
        calls, blocked = _strip_blocked_write_calls(conn, write_guard, calls)
        if blocked and not calls:
            fallback = _fallback_for_turn_state(turn_ctx, write_guard, depth=1)
            return [], fallback

    validated: List[tuple[Dict[str, Any], Dict[str, Any]]] = []
    for tc in calls:
        raw_args = tc.get("arguments")
        if not isinstance(raw_args, str) or not raw_args.strip():
            logger.bind(tag=tag).error(
                f"工具参数为空或非字符串，中止整批派发 ({tc.get('name')}): {raw_args!r}"
            )
            return None, None
        try:
            parsed_in = json.loads(raw_args, parse_constant=_reject_non_finite_json)
            if not isinstance(parsed_in, dict) or _has_non_finite_float(parsed_in):
                raise ValueError("tool arguments must be finite JSON object")
            validated.append((tc, parsed_in))
        except Exception as err:
            logger.bind(tag=tag).error(
                f"工具参数 JSON 非法，中止整批派发 ({tc.get('name')}): {err}"
            )
            return None, None
    return validated, None


STALE_TURN_SENTINEL = object()


async def dispatch_tool_if_current(
    conn: Any,
    turn_ctx: Optional[TurnContext],
    tool_call_data: Dict[str, Any],
) -> Any:
    """事件循环上的代际归属最终边界：紧邻工具真正提交前再次核验轮次归属，
    防止校验与派发之间的并发窗口导致过期轮次或已中止轮次执行写工具。
    """
    is_current = getattr(conn, "_is_turn_current", None)
    if turn_ctx is not None and callable(is_current) and not is_current(turn_ctx):
        return STALE_TURN_SENTINEL
    return await conn.func_handler.handle_llm_function_call(conn, tool_call_data)


def make_tool_exception_response(
    write_guard: WriteGuard,
    is_write: bool,
    err_code: str,
    *,
    language: Optional[str] = None,
) -> ActionResponse:
    """构造工具超时/取消/异常的统一 ActionResponse（写工具永不伪造 executed=False）。"""
    if is_write:
        unknown_reply = write_guard.get_unknown_write_reply(language)
        payload = json.dumps(
            {
                "ok": False,
                "executed": "unknown",
                "error": err_code,
                "say": unknown_reply,
            },
            ensure_ascii=False,
        )
        return ActionResponse(
            action=Action.ERROR,
            result=payload,
            response=unknown_reply,
        )
    return ActionResponse(
        action=Action.ERROR,
        result="哎呀，网络遇到点问题，请稍后再试下！",
    )


def normalize_and_classify_tool_results(
    conn: Any,
    turn_ctx: TurnContext,
    write_guard: WriteGuard,
    tool_results: List[tuple[Any, Dict[str, Any]]],
) -> List[tuple[ActionResponse, Dict[str, Any], bool, Optional[str]]]:
    """规范化 None 工具返回并按严格三态累加所有写工具执行状态（单一真源）。

    若外层 ``Action.ERROR``/``Action.NOTFOUND`` 与内层 ``STATE_CONFIRMED_SUCCESS`` 矛盾，
    按三态一致性原则强制归入 ``STATE_UNKNOWN``，杜绝把已提交写误判为未执行而放行重放。
    """
    normalized: List[tuple[ActionResponse, Dict[str, Any], bool, Optional[str]]] = []
    get_orig = getattr(conn, "_get_original_tool_name", None)
    for result, tool_call_data in tool_results:
        tname = tool_call_data.get("name", "")
        orig = get_orig(tname) if callable(get_orig) else None
        is_write = write_guard.is_write_tool(
            tname, annotations=conn._get_tool_annotations(tname), original_name=orig
        )
        if result is None:
            norm_none = write_guard.normalize_empty_tool_result(
                None, tool_name=tname, is_write=is_write
            )
            result = ActionResponse(action=Action.REQLLM, result=norm_none)
        eff_state: Optional[str] = None
        if is_write:
            raw_res = getattr(result, "result", None)
            state = write_guard.classify_tool_result_state(raw_res, is_write=True)
            if result.action in (Action.ERROR, Action.NOTFOUND):
                if state == STATE_CONFIRMED_SUCCESS:
                    state = STATE_UNKNOWN
                elif state != STATE_UNKNOWN:
                    state = STATE_CONFIRMED_NOT_EXECUTED
            eff_state = state
            turn_ctx.record_write_result(state)
        normalized.append((result, tool_call_data, is_write, eff_state))
    return normalized


def format_direct_tool_action_text(
    result: ActionResponse,
    is_write: bool,
    prompts: Any,
    write_guard: WriteGuard,
    *,
    effective_state: Optional[str] = None,
) -> str:
    """格式化 Action.RESPONSE / ERROR / NOTFOUND 直出文本，与执行记账共享同一三态真源。"""
    if is_write:
        if effective_state == STATE_UNKNOWN:
            return prompts.default_exec_unknown
        raw_for_fmt = result.result if result.result is not None else result.response
        return format_tool_exec_reply(
            raw_for_fmt, prompts=prompts, is_write=True, write_guard=write_guard
        )
    return result.response if result.response else result.result
