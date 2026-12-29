# -*- coding: utf-8 -*-
"""写操作防幻觉护栏（WriteGuard）。

面向小参数本地模型（如 4B）在 function_call 模式下的两类典型幻觉：
1. depth == 0：用户发出写操作意图（出库/入库/删除/提交/下单等）时，模型未调用任何真实工具，
   却在 direct_answer 或纯文本里口头谎称「已记录/已出库/已完成」；
2. depth > 0：本轮调用了写工具，但工具返回 None/空/连接中断/ok=false/executed=false/
   executed="unknown" 时，模型在二次推理中依然口头谎报「已为您出库/已完成」，或把未知状态
   说成确定失败并诱导用户重试导致重复写入。

设计原则：
- 严格三态分类：confirmed_success / confirmed_not_executed / unknown；
- 只有结构化 JSON 明确确认成功才判为 confirmed_success；空串、非 JSON 文本、空对象、
  ok=false、success=false 一律不能判为成功；
- 非写查询（纯问答、库存查询、检索、闲聊）以及全部写工具均已确认成功的后续回复均不缓冲，
  0 延迟开销；
- 多工具批次中任意一个写工具为失败或 unknown，均保持护栏武装；
- 不误杀诚实失败、否定句与确认追问（如「没有出库成功」「出库成功了吗？」）。
"""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any, Dict, List, Optional


class WriteExecutionState(str, Enum):
    """写工具执行结果三态。"""

    CONFIRMED_SUCCESS = "confirmed_success"
    CONFIRMED_NOT_EXECUTED = "confirmed_not_executed"
    UNKNOWN = "unknown"


STATE_CONFIRMED_SUCCESS = WriteExecutionState.CONFIRMED_SUCCESS.value
STATE_CONFIRMED_NOT_EXECUTED = WriteExecutionState.CONFIRMED_NOT_EXECUTED.value
STATE_UNKNOWN = WriteExecutionState.UNKNOWN.value

_WRITE_INTENT_RE = re.compile(
    r"(?:出库|入库|领用|移库|搬移|扣减|补货|退库|退货|"
    r"下单|购买|预订|预约|删除|移除|新增|添加|创建|修改|更新|"
    r"提交|办理|登记|记录|保存|发货|收货|转账|支付|扣款|删掉|去掉)"
    r"|\b(?:stock\s*(?:out|in)|check\s*(?:out|in)|create|delete|remove|"
    r"update|submit|order|book|record|save|transfer|deduct|restock)\b",
    re.IGNORECASE,
)

# 明确写工具名模式（优先于只读前缀判定）
_EXPLICIT_WRITE_TOOL_RE = re.compile(
    r"stock_in|stock_out|check_out|check_in|checkout|checkin|"
    r"move_|transfer|adjust|delete|remove|update|create|"
    r"submit|book|cancel|mutate|write|set_|add_|dispatch|consume|restock|"
    r"upsert|insert|patch|put_|post_|approve|reject|pay|refund",
    re.IGNORECASE,
)
# 只读工具名前缀模式（不含 check_，避免误伤 check_out 等写操作）
_READ_ONLY_TOOL_NAME_RE = re.compile(
    r"^(?:query_|search|resolve_|get_|list_|find_|describe_|read_|fetch_|lookup_)",
    re.IGNORECASE,
)
# 容易与 get_order/list_orders 混淆的写工具名模式（须在只读前缀之后判断）
_AMBIGUOUS_WRITE_TOOL_RE = re.compile(r"order", re.IGNORECASE)

# 正向宣称已完成写操作的模式
_WRITE_ACTION_NOUN = (
    r"出库|入库|移库|领用|扣减|补货|退库|退货|记录|登记|提交|保存|"
    r"创建|添加|新增|删除|移除|修改|更新|下单|预订|预约|发货|收货|转账|支付"
)
_FALSE_WRITE_CLAIM_RE = re.compile(
    rf"(?:已|已经)(?:成功)?(?:{_WRITE_ACTION_NOUN})"
    rf"|(?:已|已经)(?:帮|为)您(?:{_WRITE_ACTION_NOUN}|办理|完成|处理|执行)"
    rf"|(?:已|已经)(?:(?:帮|为)您)?(?:把|将).{{1,16}}(?:{_WRITE_ACTION_NOUN})"
    rf"|(?:{_WRITE_ACTION_NOUN}|操作)(?:操作)?(?:已记录|已登记|已完成|已提交|已执行|成功)"
    rf"|(?:已|已经)(?:完成|办理)(?:{_WRITE_ACTION_NOUN}|操作)"
    r"|\b(?:successfully\s+(?:recorded|created|deleted|updated|submitted|"
    r"booked|ordered|saved|checked\s+out|stocked\s+out|stocked\s+in)|"
    r"(?:has|have)\s+been\s+(?:recorded|created|deleted|updated|submitted|booked|ordered|"
    r"saved|checked\s+out|stocked\s+out|stocked\s+in)|"
    r"(?:i\s+have|i've)\s+(?:recorded|created|deleted|updated|submitted|booked|ordered|"
    r"saved|checked\s+out|stocked\s+out|stocked\s+in|deducted|restocked))\b",
    re.IGNORECASE,
)

# 按标点切分分句（保留分句末尾标点，便于区分「已为您出库，请问还有其他需要吗？」）
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[，,。！!；;？?\n])")
# 单分句内的疑问/确认词
_CLAUSE_QUESTION_RE = re.compile(
    r"[？?]|吗|呢|是否|能否|可否|可不可以|行不行|好不好|请确认|确认一下|确认下|"
    r"有没有|是不是|了没|了吗|"
    r"\b(?:confirm\s+(?:if|whether)|if\s+(?:it|this|that)\s+(?:has|was))\b",
    re.IGNORECASE,
)
# 分句内出现在命中词之前的否定前缀
_NEGATION_BEFORE_RE = re.compile(
    r"(?:没有|未能|没能|尚未|暂未|并未|还未|无法|不能|失败|未|没|不|别|不要|不是|并非)|"
    r"\b(?:not|never|failed|unable|cannot|can't|didn't|wasn't|hasn't|haven't|isn't|no)\b",
    re.IGNORECASE,
)
# 分句内紧跟在命中词之后的否定/疑问后缀
_NEGATION_AFTER_RE = re.compile(r"^\s*(?:失败|了吗|了没|吗|否|吧\?|吗\?)")
# unknown 状态下严禁模型谎称"未执行"或诱导用户直接重试
_UNSAFE_RETRY_OR_NOT_EXEC_RE = re.compile(
    r"(?:请|可以|您)?(?:稍后|重新|再次|再)?(?:重试|再试一次|再试)|"
    r"(?:未执行|没有执行|没执行|并未执行)|"
    r"\b(?:please\s+retry|try\s+again|retry\s+later|was\s+not\s+executed|not\s+executed)\b",
    re.IGNORECASE,
)

DEFAULT_FALLBACK_REPLY = "抱歉，系统没有执行该操作，请再说明一次具体对象和数量。"
DEFAULT_FAILED_WRITE_REPLY = "抱歉，操作未能执行成功，请稍后重试。"
DEFAULT_UNKNOWN_WRITE_REPLY = "操作超时或执行状态未知，请先核对系统记录后再决定是否重试。"

DEFAULT_FALLBACK_REPLIES = {
    "zh": DEFAULT_FALLBACK_REPLY,
    "en": "Sorry, that action was not executed. Please repeat the specific item and quantity.",
}
DEFAULT_FAILED_WRITE_REPLIES = {
    "zh": DEFAULT_FAILED_WRITE_REPLY,
    "en": "Sorry, the action could not be completed. Please try again later.",
}

DEFAULT_UNKNOWN_WRITE_REPLIES = {
    "zh": DEFAULT_UNKNOWN_WRITE_REPLY,
    "en": "The action timed out or its status is unknown. Please check the system before retrying.",
}

DEFAULT_RAW_TOOL_LEAK_REPLIES = {
    "zh": "抱歉，刚才没处理好，请再说一遍。",
    "en": "Sorry, I couldn't complete that request just now. Please try again.",
}

DEFAULT_TRANSLATION_FAIL_REPLIES = {
    "zh": "抱歉，刚才没整理好回复，请再试一次。",
    "en": "Sorry, I couldn't format that response right now. Please try again.",
}

# 畸形/裸 JSON 工具调用泄漏判定（覆盖任意键顺序、缺引号、缺下划线、大小写变体及 <tool_call> 标签）
# 典型样本：
# - {"functionname": "querystock, arguments": {"product_name": "M4"}}
# - {"arguments": {"product_name": "M4"}, "name": "query_stock"}
_RAW_TOOL_CALL_LEAK_RE = re.compile(
    r"(?:"
    r"<tool_call\b"
    r"|\{\s*[\"']?function_?\s*name[\"']?\s*[:=]"
    r"|\{\s*[\"']?tool_?\s*name[\"']?\s*[:=]"
    r"|\{\s*[\"']?name[\"']?\s*[:=][^}]{0,160}\b(?:arguments?|args|params|parameters)\b[\"']?\s*[:=]"
    r"|\{\s*[\"']?(?:arguments?|args|params|parameters)[\"']?\s*[:=].{0,240}\b(?:name|function_?\s*name|tool_?\s*name)\b[\"']?\s*[:=]"
    r"|\{\s*[\"']?tool[\"']?\s*[:=][^}]{0,160}\b(?:arguments?|args|params|parameters)\b[\"']?\s*[:=]"
    r"|\{\s*[\"']?function[\"']?\s*[:=]\s*\{"
    r"|\{\s*[\"']?type[\"']?\s*[:=]\s*[\"']function[\"']"
    r"|\{\s*[\"']?arguments?[\"']?\s*[:=]\s*\{"
    r")",
    re.IGNORECASE | re.DOTALL,
)

# 自定义配置正则安全限制（防 ReDoS）
_MAX_EXTRA_PATTERN_ITEMS = 32
_MAX_EXTRA_PATTERN_LEN = 64
_NESTED_QUANTIFIER_RE = re.compile(
    r"\([^()]*[+*][^()]*\)\s*[+*?{]"
    r"|\([^()]*\{[0-9,]+\}[^()]*\)\s*[+*?{]"
    r"|\[[^\]]*\]\s*[+*]\s*\[[^\]]*\]\s*[+*]"
)


def is_potential_raw_tool_call_prefix(text: Optional[str]) -> bool:
    """流式首包前缀判定：仅当开头可能发展为裸 JSON / ``<tool_call>`` / 代码块工具调用时返回 True。

    正常纯文本回复首字不匹配，保持 0 延迟流式播报。
    """
    if not text or not isinstance(text, str):
        return False
    stripped = text.lstrip()
    if not stripped:
        return False
    first = stripped[0]
    if first == "{":
        return True
    if first == "<":
        low = stripped.lower()
        target = "<tool_call"
        if len(low) <= len(target):
            return target.startswith(low)
        return low.startswith(target)
    if first == "`":
        low = stripped.lower()
        if len(low) < 3:
            return "```".startswith(low)
        return low.startswith("```")
    return False


def is_raw_tool_call_leak(text: Optional[str]) -> bool:
    """判断纯文本回复是否形似畸形裸 JSON / ``<tool_call>`` 工具调用泄漏。"""
    if not text or not isinstance(text, str):
        return False
    return bool(_RAW_TOOL_CALL_LEAK_RE.search(text))


def _norm_wg_lang(lang: Optional[str]) -> str:
    raw = (lang or "zh").strip().lower().split("-")[0].split("_")[0]
    return "en" if raw in ("en", "english") else "zh"


def is_unsafe_regex_pattern(pattern: str) -> bool:
    """检测可能导致回溯爆炸（ReDoS）的嵌套量词模式。"""
    return bool(_NESTED_QUANTIFIER_RE.search(pattern or ""))


def _extract_safe_extra_items(raw: Any) -> List[str]:
    if not raw:
        return []
    candidates: List[str] = []
    if isinstance(raw, str):
        text = raw.strip()
        if text:
            candidates.append(text)
    elif isinstance(raw, (list, tuple, set)):
        for entry in raw:
            if isinstance(entry, str) and entry.strip():
                candidates.append(entry.strip())
    out: List[str] = []
    for item in candidates[:_MAX_EXTRA_PATTERN_ITEMS]:
        if len(item) > _MAX_EXTRA_PATTERN_LEN:
            continue
        out.append(item)
    return out


def _compile_extra_pattern(raw: Any, *, literal_default: bool = True) -> Optional[re.Pattern]:
    """安全编译可选的扩展词表或正则片段：

    - 限制最多 32 条、每条最长 64 字符；
    - ``literal_default=True`` 时默认按 ``re.escape`` 字面匹配（显式 ``re:`` 前缀才按正则编译）；
    - 对任何正则模式拒绝嵌套量词（ReDoS 防护），不安全或非法正则自动降级为字面转义或跳过。
    """
    items = _extract_safe_extra_items(raw)
    if not items:
        return None
    parts: List[str] = []
    for item in items:
        if item.startswith("re:"):
            expr = item[3:].strip()
            if not expr or is_unsafe_regex_pattern(expr):
                continue
            try:
                re.compile(expr)
                parts.append(f"(?:{expr})")
            except re.error:
                continue
        elif literal_default:
            parts.append(re.escape(item))
        else:
            if is_unsafe_regex_pattern(item):
                parts.append(re.escape(item))
                continue
            try:
                re.compile(item)
                parts.append(f"(?:{item})")
            except re.error:
                parts.append(re.escape(item))
    if not parts:
        return None
    try:
        return re.compile("|".join(parts), re.IGNORECASE)
    except re.error:
        return None


def _compile_extra_false_claim_pattern(raw: Any) -> Optional[re.Pattern]:
    """基于 ``write_intent_extra_verbs`` 构建附加虚假成功宣称检测正则。"""
    items = _extract_safe_extra_items(raw)
    if not items:
        return None
    verb_parts: List[str] = []
    for item in items:
        if item.startswith("re:"):
            expr = item[3:].strip()
            if not expr or is_unsafe_regex_pattern(expr):
                continue
            try:
                re.compile(expr)
                verb_parts.append(f"(?:{expr})")
            except re.error:
                continue
        else:
            verb_parts.append(re.escape(item))
    if not verb_parts:
        return None
    verbs = "|".join(verb_parts)
    pattern = (
        rf"(?:已|已经)(?:成功)?(?:{verbs})"
        rf"|(?:已|已经)(?:帮|为)您(?:{verbs})"
        rf"|(?:已|已经)(?:(?:帮|为)您)?(?:把|将).{{1,20}}(?:{verbs})"
        rf"|(?:{verbs})(?:了|完毕|完成|成功)(?:[，,。！!；;\s]|$)"
    )
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error:
        return None


class _DualMethod:
    """兼容类调用（``WriteGuard.fn(...)``）与实例调用（``wg.fn(...)``）。"""

    def __init__(self, func):
        self._func = func

    def __get__(self, obj, owner):
        def _bound(*args, **kwargs):
            return self._func(obj, *args, **kwargs)

        return _bound


class WriteGuard:
    """无行业硬编码的写操作防幻觉护栏（支持通过配置扩展写动词与写工具模式）。"""

    def __init__(
        self,
        fallback_reply: Optional[str] = None,
        failed_write_reply: Optional[str] = None,
        unknown_write_reply: Optional[str] = None,
        language: str = "zh",
        write_intent_extra_verbs: Any = None,
        write_tool_extra_patterns: Any = None,
    ):
        self._custom_fallback_reply = (
            fallback_reply.strip() if isinstance(fallback_reply, str) and fallback_reply.strip() else None
        )
        self._custom_failed_write_reply = (
            failed_write_reply.strip()
            if isinstance(failed_write_reply, str) and failed_write_reply.strip()
            else None
        )
        self._custom_unknown_write_reply = (
            unknown_write_reply.strip()
            if isinstance(unknown_write_reply, str) and unknown_write_reply.strip()
            else None
        )
        self.language = _norm_wg_lang(language)
        self.fallback_reply = self.get_fallback_reply(self.language)
        self.failed_write_reply = self.get_failed_write_reply(self.language)
        self.unknown_write_reply = self.get_unknown_write_reply(self.language)
        self._extra_write_intent_re = _compile_extra_pattern(
            write_intent_extra_verbs, literal_default=True
        )
        self._extra_false_claim_re = _compile_extra_false_claim_pattern(
            write_intent_extra_verbs
        )
        self._extra_write_tool_re = _compile_extra_pattern(
            write_tool_extra_patterns, literal_default=False
        )

    def set_language(self, language: Optional[str]) -> None:
        """切换 WriteGuard 兜底提示语种（不覆盖显式自定义的 fallback 文案）。"""
        self.language = _norm_wg_lang(language)
        self.fallback_reply = self.get_fallback_reply(self.language)
        self.failed_write_reply = self.get_failed_write_reply(self.language)
        self.unknown_write_reply = self.get_unknown_write_reply(self.language)

    def get_fallback_reply(self, language: Optional[str] = None) -> str:
        if self._custom_fallback_reply:
            return self._custom_fallback_reply
        lang = _norm_wg_lang(language or self.language)
        return DEFAULT_FALLBACK_REPLIES.get(lang, DEFAULT_FALLBACK_REPLY)

    def get_failed_write_reply(self, language: Optional[str] = None) -> str:
        if self._custom_failed_write_reply:
            return self._custom_failed_write_reply
        lang = _norm_wg_lang(language or self.language)
        return DEFAULT_FAILED_WRITE_REPLIES.get(lang, DEFAULT_FAILED_WRITE_REPLY)

    def get_unknown_write_reply(self, language: Optional[str] = None) -> str:
        if self._custom_unknown_write_reply:
            return self._custom_unknown_write_reply
        lang = _norm_wg_lang(language or self.language)
        return DEFAULT_UNKNOWN_WRITE_REPLIES.get(lang, DEFAULT_UNKNOWN_WRITE_REPLY)

    @_DualMethod
    def is_write_intent(self, query: Optional[str]) -> bool:
        """判断用户输入是否包含写操作意图（兼容类/实例调用，支持配置扩展动词）。"""
        if not query or not isinstance(query, str):
            return False
        if _WRITE_INTENT_RE.search(query):
            return True
        extra_re = getattr(self, "_extra_write_intent_re", None) if self is not None else None
        return bool(extra_re and extra_re.search(query))

    @_DualMethod
    def is_write_tool(
        self,
        tool_name: Optional[str],
        annotations: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """判断工具是否属于写操作工具（兼容类/实例调用，支持 MCP annotations 与配置扩展）。"""
        name = (tool_name or "").strip()
        if not name or name == "direct_answer":
            return False
        extra_re = getattr(self, "_extra_write_tool_re", None) if self is not None else None
        if extra_re and extra_re.search(name):
            return True
        if isinstance(annotations, dict) and isinstance(
            annotations.get("readOnlyHint"), bool
        ):
            return not annotations["readOnlyHint"]
        if _EXPLICIT_WRITE_TOOL_RE.search(name):
            return True
        if _READ_ONLY_TOOL_NAME_RE.search(name):
            return False
        if _AMBIGUOUS_WRITE_TOOL_RE.search(name):
            return True
        return True

    @staticmethod
    def is_empty_tool_result(raw_result: Any) -> bool:
        """判断工具返回是否为 None、空串或字面量 None/null。"""
        if raw_result is None:
            return True
        if isinstance(raw_result, str):
            return raw_result.strip().lower() in ("", "none", "null")
        return False

    @classmethod
    def normalize_empty_tool_result(
        cls, raw_result: Any, tool_name: Optional[str] = None
    ) -> str:
        """将 None/空/字面量 None/null 工具返回转为结构化错误 JSON，防止空结果诱发 4B 幻觉。"""
        if cls.is_empty_tool_result(raw_result):
            payload = {
                "ok": False,
                "executed": False,
                "error": "empty_tool_result",
                "say": "工具调用无返回或连接中断，未执行任何操作，严禁告知用户已成功。",
            }
            if tool_name:
                payload["tool"] = tool_name
            return json.dumps(payload, ensure_ascii=False)
        return raw_result if isinstance(raw_result, str) else str(raw_result)

    @classmethod
    def classify_tool_result_state(cls, raw_result: Any) -> str:
        """严格三态分类工具返回结果。

        返回值：
        - ``"confirmed_success"``：结构化 JSON 明确确认执行成功（无矛盾失败字段）
        - ``"unknown"``：执行状态未知或超时（绝不得诱导重试或谎称未执行/已成功）
        - ``"confirmed_not_executed"``：确定未执行或无法确认成功（含空串、非 JSON、``{}``、
          ``ok=false``、``success=false``、``executed=false``）
        """
        if cls.is_empty_tool_result(raw_result):
            return STATE_CONFIRMED_NOT_EXECUTED

        parsed = None
        if isinstance(raw_result, dict):
            parsed = raw_result
        elif isinstance(raw_result, str):
            try:
                obj = json.loads(raw_result.strip())
                if isinstance(obj, dict):
                    parsed = obj
            except Exception:
                parsed = None

        if not isinstance(parsed, dict) or not parsed:
            return STATE_CONFIRMED_NOT_EXECUTED

        executed = parsed.get("executed")
        if isinstance(executed, str) and executed.strip().lower() == "unknown":
            return STATE_UNKNOWN
        if executed is False:
            return STATE_CONFIRMED_NOT_EXECUTED

        status = str(parsed.get("status") or "").strip().lower()
        if status in ("unknown", "timeout", "timed_out"):
            return STATE_UNKNOWN
        if status in ("error", "failed", "fail", "interrupted", "cancelled", "canceled"):
            return STATE_CONFIRMED_NOT_EXECUTED

        err = parsed.get("error")
        if err:
            err_norm = str(err).strip().lower()
            if err_norm in ("tool_timeout", "timeout", "unknown", "execution_unknown"):
                return STATE_UNKNOWN
            return STATE_CONFIRMED_NOT_EXECUTED

        if parsed.get("ok") is False or parsed.get("success") is False:
            return STATE_CONFIRMED_NOT_EXECUTED

        if (
            executed is True
            or parsed.get("ok") is True
            or parsed.get("success") is True
            or status in ("ok", "success", "succeeded", "completed", "done")
        ):
            return STATE_CONFIRMED_SUCCESS

        # 其余未带显式成功标记的 JSON 对象保守判为未确认成功
        return STATE_CONFIRMED_NOT_EXECUTED

    @classmethod
    def classify_tool_result_success(cls, raw_result: Any) -> bool:
        """向后兼容封装：仅当三态分类为 confirmed_success 时返回 True。"""
        return cls.classify_tool_result_state(raw_result) == STATE_CONFIRMED_SUCCESS

    @_DualMethod
    def is_false_write_claim(self, text: Optional[str]) -> bool:
        """判断回复文本是否在肯定地宣称写操作已成功完成（同步支持 ``write_intent_extra_verbs``）。

        按分句判断：忽略疑问/确认分句与否定前缀分句，避免误杀
        「没有出库成功」「未能出库成功」「还没关掉」「请确认是否已删除？」「关掉了吗？」。
        """
        if not text or not isinstance(text, str):
            return False
        extra_claim_re = (
            getattr(self, "_extra_false_claim_re", None) if self is not None else None
        )
        patterns = (
            (_FALSE_WRITE_CLAIM_RE, extra_claim_re)
            if extra_claim_re is not None
            else (_FALSE_WRITE_CLAIM_RE,)
        )
        for clause in _CLAUSE_SPLIT_RE.split(text):
            c = clause.strip()
            if not c:
                continue
            if _CLAUSE_QUESTION_RE.search(c):
                continue
            for pat in patterns:
                for m in pat.finditer(c):
                    prefix = c[max(0, m.start() - 12) : m.start()]
                    suffix = c[m.end() : m.end() + 6]
                    if _NEGATION_BEFORE_RE.search(prefix):
                        continue
                    if _NEGATION_AFTER_RE.search(suffix):
                        continue
                    return True
        return False

    claims_write_success = is_false_write_claim

    @staticmethod
    def suggests_retry_or_not_executed(text: Optional[str]) -> bool:
        """判断文本是否提示重试或宣称未执行（用于 unknown 状态防双写拦截）。"""
        if not text or not isinstance(text, str):
            return False
        return bool(_UNSAFE_RETRY_OR_NOT_EXEC_RE.search(text))

    def should_arm(
        self,
        depth: int,
        query: Optional[str],
        functions: Optional[List[Dict[str, Any]]],
        *,
        turn_write_intent: bool = False,
        turn_write_tool_succeeded: bool = False,
        turn_write_tool_failed: bool = False,
        turn_write_tool_unknown: bool = False,
    ) -> bool:
        """判断是否需要在当前推理层缓冲并校验写操作幻觉：

        - depth == 0：存在非 direct_answer 真实工具且命中写意图时武装；
        - depth > 0：只要本轮存在失败或 unknown 写工具，必须武装（1 个成功工具绝不能覆盖）；
          若本轮全部写工具均已确认成功（无失败、无 unknown）或本轮为非写查询，则 0 延迟不武装。
        """
        if depth == 0:
            if not query or not functions:
                return False
            has_real_tool = any(
                (f.get("function") or {}).get("name") != "direct_answer"
                for f in functions
                if isinstance(f, dict)
            )
            if not has_real_tool:
                return False
            return self.is_write_intent(query)

        if turn_write_tool_unknown or turn_write_tool_failed:
            return True
        if turn_write_tool_succeeded:
            return False
        return bool(turn_write_intent)

    @staticmethod
    def has_real_tool_call(tool_calls_list: Optional[List[Dict[str, Any]]]) -> bool:
        """本次 LLM 输出是否包含至少一个非 direct_answer 的真实工具调用。"""
        return any(
            tc.get("name") != "direct_answer"
            for tc in (tool_calls_list or [])
            if isinstance(tc, dict)
        )

    @staticmethod
    def build_retry_system_message(
        functions: Optional[List[Dict[str, Any]]] = None,
        *,
        language: Optional[str] = None,
    ) -> Dict[str, str]:
        """构造通用纠偏系统提示（动态列出当前可用真实工具名，无行业硬编码）。"""
        real_names = [
            (f.get("function") or {}).get("name")
            for f in (functions or [])
            if isinstance(f, dict)
            and (f.get("function") or {}).get("name")
            and (f.get("function") or {}).get("name") != "direct_answer"
        ]
        if _norm_wg_lang(language) == "en":
            tools_hint = (
                f" (available tools: {', '.join(real_names[:10])})"
                if real_names
                else ""
            )
            return {
                "role": "system",
                "content": (
                    f"System guard: you did not call any real execution tool{tools_hint}. "
                    "Never claim an action has been recorded, completed, or executed without a tool call. "
                    "Call the appropriate real tool now if the user requested a write action; "
                    "if required arguments (such as item or quantity) are missing, ask the user directly instead of fabricating success."
                ),
            }
        tools_hint = f"（当前可用工具：{', '.join(real_names[:10])}）" if real_names else ""
        return {
            "role": "system",
            "content": (
                f"系统拦截：你刚才没有调用任何真实执行工具{tools_hint}，"
                "严禁口头声称「已记录/已完成/已执行」。"
                "如果用户要求执行写操作，现在必须立即调用对应的真实工具；"
                "若缺少必要参数（如名称或数量），请直接向用户追问，切勿虚构执行结果。"
            ),
        }

    @staticmethod
    def get_raw_tool_leak_fallback(language: Optional[str] = None) -> str:
        """返回畸形裸 JSON 工具调用泄漏重试失败后的本地化兜底话术。"""
        lang = _norm_wg_lang(language)
        return DEFAULT_RAW_TOOL_LEAK_REPLIES.get(lang, DEFAULT_RAW_TOOL_LEAK_REPLIES["zh"])

    @staticmethod
    def get_translation_fail_fallback(language: Optional[str] = None) -> str:
        """返回 Layer 2 翻译兜底失败后的本地化安全话术（绝不放行原文中文）。"""
        lang = _norm_wg_lang(language)
        return DEFAULT_TRANSLATION_FAIL_REPLIES.get(
            lang, DEFAULT_TRANSLATION_FAIL_REPLIES["en"]
        )

    @staticmethod
    def build_raw_tool_leak_retry_system_message(
        functions: Optional[List[Dict[str, Any]]] = None,
        *,
        language: Optional[str] = None,
    ) -> Dict[str, str]:
        """构造极短纠错 system 提示，要求通过结构化 tool_calls 调用，严禁输出裸 JSON 文本。"""
        real_names = [
            (f.get("function") or {}).get("name")
            for f in (functions or [])
            if isinstance(f, dict)
            and (f.get("function") or {}).get("name")
            and (f.get("function") or {}).get("name") != "direct_answer"
        ]
        if _norm_wg_lang(language) == "en":
            tools_hint = (
                f" Available tools: {', '.join(real_names[:10])}."
                if real_names
                else ""
            )
            return {
                "role": "system",
                "content": (
                    "System correction: do NOT output raw JSON or <tool_call> tags as plain text. "
                    f"Use a structured tool_calls invocation instead.{tools_hint} "
                    "If no tool is needed, reply in concise plain English."
                ),
            }
        tools_hint = f"（可用工具：{', '.join(real_names[:10])}）" if real_names else ""
        return {
            "role": "system",
            "content": (
                "系统纠错：不要把裸 JSON 或 <tool_call> 标签当成纯文本输出。"
                f"请改用结构化 tool_calls 发起调用{tools_hint}；"
                "若无需调用工具，请直接用简洁自然语言回复。"
            ),
        }
