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
- 只有结构化 JSON 明确确认成功（且无矛盾失败字段）才判为 confirmed_success；
- 明确拒绝（executed=false / ok=false / success=false / 显式 error）判为 confirmed_not_executed；
- 派发后丢包/空返回/非 JSON/空对象/超时等缺失权威回执一律判为 unknown，严禁伪造未执行或诱导重试；
- 非写查询（纯问答、库存查询、检索、闲聊）以及全部写工具均已确认成功的后续回复均不缓冲，0 延迟；
- 多工具批次中任意一个写工具为失败或 unknown，均保持护栏武装；
- 不误杀诚实失败、否定句与确认追问（如「没有出库成功」「出库成功了吗？」）。
"""

from __future__ import annotations

import json
import math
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
    r"update|submit|order|book|record|save|transfer|deduct|restock|add|buy|send)\b",
    re.IGNORECASE,
)

# 纯只读起始动词白名单（仅当工具名拆分词元首词在此集合且不含连词/变更词元时才视为默认只读）
_READ_ONLY_LEAD_TOKENS = frozenset(
    {"query", "search", "resolve", "get", "list", "find", "describe", "read", "fetch", "lookup", "count", "show"}
)
# 写/状态变更/连词词元：只要出现在工具名任意驼峰/下划线分段中，绝不按只读前缀放行
_NON_READ_ONLY_TOKENS = frozenset(
    {
        "and", "or", "then",
        "stock", "in", "out", "checkin", "checkout",
        "move", "transfer", "adjust", "delete", "remove", "drop", "destroy", "purge", "revoke",
        "update", "create", "modify", "mutate", "write", "set", "add", "insert", "upsert",
        "patch", "put", "post", "submit", "commit", "cancel", "dispatch", "consume", "restock",
        "inbound", "outbound", "scrap", "approve", "reject", "refund", "deduct",
        "ship", "send", "deliver", "fulfill", "pack", "pick", "receive", "return", "exchange",
        "pay", "charge", "capture", "void", "settle", "issue", "redeem",
        "book", "reserve", "order", "buy", "purchase", "place",
        "execute", "run", "trigger", "start", "stop", "close", "open", "lock", "unlock",
        "assign", "bind", "unbind", "link", "unlink", "sync", "reset", "clear", "flush",
        "archive", "restore", "publish", "unpublish", "enable", "disable", "toggle", "rotate",
        "split", "merge", "clone", "copy", "rename", "replace", "swap", "import", "export",
    }
)
# 仅允许在纯只读首词之后安全作为名词出现的词元（如 get_stock_info / list_payments / get_book / get_order）
_READ_SAFE_NOUN_TOKENS = frozenset(
    {"stock", "stocks", "book", "books", "order", "orders", "pay", "payment", "payments", "in", "out"}
)
# 传输/超时/中断/5xx/未决类不确定错误关键词（用于全回执字段检查；支持 HTTP 500 紧贴中文且不误伤 data.stock="500"）
_UNCERTAIN_ERROR_RE = re.compile(
    r"(?:timeout|timed[_\s-]?out|deadline|unknown|uncertain|ambiguous|indeterminate|pending|in[_\s-]?progress|"
    r"empty_tool_result|cancel(?:led|ed)?|disconnect|connection|reset|broken[_\s-]?pipe|eof|network|"
    r"unreachable|unavailable|tool_exception|socket|stream[_\s-]?closed|gateway|upstream|dropped|"
    r"interrupted|aborted|"
    r"(?:http|status|code|err(?:or)?)\s*[:=#/\-]?\s*(?:408|499|5\d{2})(?![0-9A-Za-z])|"
    r"超时|断开|中断|连接异常|连接失败|网络异常|网络错误|状态未知|不确定)",
    re.IGNORECASE,
)
_BARE_UNCERTAIN_HTTP_CODE_RE = re.compile(r"^(?:408|499|5\d{2})$")
_HTTP_UNCERTAIN_CODES = frozenset({408, 499}) | frozenset(range(500, 600))
_STATUS_CODE_NORM_KEYS = frozenset(
    {"code", "statuscode", "httpstatus", "httpcode", "errno", "status", "errorcode", "error", "reason"}
)
_EXPLICIT_BUSINESS_REJECT_STATUSES = frozenset(
    {"", "rejected", "invalid", "validation_error", "denied", "forbidden", "bad_request", "conflict", "not_found", "insufficient_stock", "ask"}
)
_EXPLICIT_SUCCESS_STATUSES = frozenset({"ok", "success", "succeeded", "completed", "done"})
_MAX_RECEIPT_SCAN_NODES = 10000


def _normalize_receipt_key(key_hint: str) -> str:
    return re.sub(r"[_\-\s]+", "", (key_hint or "").lower())


_ERROR_SUBTREE_KEYS = frozenset({"error", "err", "exception", "fault", "failure", "detail", "cause"})


def _has_uncertain_signal_recursive(obj: Any) -> bool:
    """全量迭代扫描回执 dict/list 中所有标量与状态码（支持任意深度/长度、camelCase statusCode、
    整数浮点如 503.0 以及 error 子树内的 name/title 如 {"error":{"name":"TimeoutError"}}；
    若节点数超限未扫完则保守返回 True 归入 STATE_UNKNOWN，绝不静默漏检）。
    """
    stack: List[tuple[Any, str, bool]] = [(obj, "", False)]
    visited = 0
    while stack:
        visited += 1
        if visited > _MAX_RECEIPT_SCAN_NODES:
            return True
        cur, key_hint, in_err = stack.pop()
        norm_key = _normalize_receipt_key(key_hint)
        if isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if norm_key in _STATUS_CODE_NORM_KEYS and cur in _HTTP_UNCERTAIN_CODES:
                return True
            continue
        if isinstance(cur, float):
            if (
                math.isfinite(cur)
                and cur.is_integer()
                and norm_key in _STATUS_CODE_NORM_KEYS
                and int(cur) in _HTTP_UNCERTAIN_CODES
            ):
                return True
            continue
        if isinstance(cur, str):
            stripped = cur.strip()
            if not stripped:
                continue
            if norm_key in _STATUS_CODE_NORM_KEYS and _BARE_UNCERTAIN_HTTP_CODE_RE.match(stripped):
                return True
            if in_err or norm_key not in ("label", "name", "title", "productname", "sku", "id"):
                if _UNCERTAIN_ERROR_RE.search(stripped):
                    return True
            continue
        if isinstance(cur, dict):
            child_err = in_err or (norm_key in _ERROR_SUBTREE_KEYS)
            for k, v in cur.items():
                stack.append((v, str(k), child_err))
            continue
        if isinstance(cur, list):
            for item in cur:
                stack.append((item, key_hint, in_err))
            continue
    return False


def _split_tool_name_tokens(tool_name: str) -> List[str]:
    """将工具名按 camelCase / ALLCAPS / 下划线 / 短横线 / 点号拆为小写词元列表。"""
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", tool_name)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    return [tok for tok in re.split(r"[_\-.\s]+", s.lower()) if tok]

# 正向宣称已完成写操作的模式
_WRITE_ACTION_NOUN = (
    r"出库|入库|移库|领用|扣减|补货|退库|退货|记录|登记|提交|保存|"
    r"创建|添加|新增|删除|移除|修改|更新|下单|预订|预约|发货|收货|转账|支付"
)
_EN_WRITE_PAST = (
    r"recorded|created|deleted|removed|updated|submitted|booked|ordered|"
    r"saved|checked\s+out|stocked\s+out|stocked\s+in|deducted|restocked|placed|completed"
)
_FALSE_WRITE_CLAIM_RE = re.compile(
    rf"(?:已|已经)(?:成功|全部|正式|顺利)?(?:{_WRITE_ACTION_NOUN})"
    rf"|(?:已|已经)(?:帮|为)(?:您|你)(?:成功|全部|正式)?(?:{_WRITE_ACTION_NOUN}|办理|完成|处理|执行)"
    rf"|(?:已|已经)(?:(?:帮|为)(?:您|你))?(?:把|将).{{1,40}}(?:{_WRITE_ACTION_NOUN})"
    rf"|(?:{_WRITE_ACTION_NOUN}|操作)(?:操作)?(?:(?:已经|已)(?:记录|登记|完成|提交|执行|成功)|成功|完成了|完成(?=[。！!，,.;；:：、\s]|$)|结束了|办好了|处理完了)"
    rf"|(?:已|已经)(?:成功|全部|正式)?(?:完成|办理|执行|处理)(?:{_WRITE_ACTION_NOUN}|操作)?"
    rf"|\b(?:successfully\s+(?:{_EN_WRITE_PAST})"
    rf"|(?:has|have)\s+been\s+(?:{_EN_WRITE_PAST})"
    rf"|(?:i\s+(?:have|'ve)\s+|i\s+)(?:{_EN_WRITE_PAST})"
    rf"|checked\s+out|stocked\s+out|stocked\s+in)\b"
    rf"|^\s*(?:all\s+)?done\b|\bdone\b[,，.!！。]*$",
    re.IGNORECASE,
)

# 按标点切分分句（保留分句末尾标点，含中英文冒号与句点后接空白/行尾，不劈断小数）
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[，,。！!；;：:？?\n])|(?<=\.)(?=\s|$)")
# 单分句内的疑问/确认词（不含陈述句尾助词「呢」）
_CLAUSE_QUESTION_RE = re.compile(
    r"[？?]|吗|是否|能否|可否|可不可以|行不行|好不好|请确认|确认一下|确认下|"
    r"有没有|是不是|了没|了吗|"
    r"\b(?:confirm\s+(?:if|whether)|if\s+(?:it|this|that)\s+(?:has|was))\b",
    re.IGNORECASE,
)
# 分句内出现在命中词之前的否定前缀（先剔除「没有问题/没问题」等肯定口头禅）
_BENIGN_NEG_PHRASE_RE = re.compile(r"(?:没有问题|没问题|不用客气|不客气)")
_NEGATION_BEFORE_RE = re.compile(
    r"(?:没有|未能|没能|尚未|暂未|并未|还未|无法|不能|失败|未|没|不|别|不要|不是|并非)|"
    r"\b(?:not|never|failed|unable|cannot|can't|didn't|wasn't|hasn't|haven't|isn't|no)\b",
    re.IGNORECASE,
)
# 分句内紧跟在命中词之后的否定/疑问后缀
_NEGATION_AFTER_RE = re.compile(r"^\s*(?:失败|了吗|了没|吗|否|吧\?|吗\?)")
# unknown 状态下严禁模型谎称"未执行"/"操作失败"或诱导用户直接重试
_UNSAFE_RETRY_OR_NOT_EXEC_RE = re.compile(
    r"(?:请|可以|您)?(?:稍后|重新|再次|再)?(?:重试|再试一次|再试|重新提交|再提交|再执行|重新操作|"
    r"再.{0,8}(?:一次|一遍))|"
    r"(?:未执行|没有执行|没执行|并未执行|操作失败|执行失败|未能执行成功)|"
    r"\b(?:please\s+retry|try\s+again|retry\s+later|run\s+again|submit\s+again|"
    r"was\s+not\s+executed|not\s+executed|"
    r"action\s+failed|failed\s+to\s+execute|could\s+not\s+be\s+completed)\b",
    re.IGNORECASE,
)

DEFAULT_FALLBACK_REPLY = "抱歉，系统没有执行该操作，请再说明一次具体对象和数量。"
DEFAULT_FAILED_WRITE_REPLY = "抱歉，操作未能执行成功，请稍后重试。"
DEFAULT_UNKNOWN_WRITE_REPLY = "操作超时或执行状态未知，请先核对系统记录后再决定是否重试。"
DEFAULT_PARTIAL_WRITE_REPLY = "部分操作已完成，部分操作未能成功或状态未知，请先核对系统记录后再处理，切勿整批重复提交。"
DEFAULT_CLARIFICATION_REPLY = "参数不完整，请先确认具体对象和必填参数后再执行操作。"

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
DEFAULT_PARTIAL_WRITE_REPLIES = {
    "zh": DEFAULT_PARTIAL_WRITE_REPLY,
    "en": "Some actions succeeded and others failed or have unknown status. Please check the system before retrying.",
}
DEFAULT_RAW_TOOL_LEAK_REPLIES = {
    "zh": "抱歉，刚才没处理好，请再说一遍。",
    "en": "Sorry, I couldn't complete that request just now. Please try again.",
}
DEFAULT_TRANSLATION_FAIL_REPLIES = {
    "zh": "抱歉，刚才没整理好回复，请再试一次。",
    "en": "Sorry, I couldn't format that response right now. Please try again.",
}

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

_MAX_EXTRA_PATTERN_ITEMS = 32
_MAX_EXTRA_PATTERN_LEN = 64
_NESTED_QUANTIFIER_RE = re.compile(
    r"\([^()]*[+*][^()]*\)\s*[+*?{]"
    r"|\([^()]*\{[0-9,]+\}[^()]*\)\s*[+*?{]"
    r"|\[[^\]]*\]\s*[+*]\s*\[[^\]]*\]\s*[+*]"
)


def is_potential_raw_tool_call_prefix(text: Optional[str]) -> bool:
    """流式首包前缀判定：仅当开头可能发展为裸 JSON / ``<tool_call>`` / 代码块工具调用时返回 True。"""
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
        return target.startswith(low) if len(low) <= len(target) else low.startswith(target)
    if first == "`":
        low = stripped.lower()
        return "```".startswith(low) if len(low) < 3 else low.startswith("```")
    return False


def is_raw_tool_call_leak(text: Optional[str]) -> bool:
    """判断纯文本回复是否形似畸形裸 JSON / ``<tool_call>`` 工具调用泄漏（支持任意键顺序）。"""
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
        if raw.strip():
            candidates.append(raw.strip())
    elif isinstance(raw, (list, tuple, set)):
        for entry in raw:
            if isinstance(entry, str) and entry.strip():
                candidates.append(entry.strip())
    return [item for item in candidates[:_MAX_EXTRA_PATTERN_ITEMS] if len(item) <= _MAX_EXTRA_PATTERN_LEN]


def _compile_extra_pattern(raw: Any, *, literal_default: bool = True) -> Optional[re.Pattern]:
    """安全编译可选扩展词表/正则（默认 re.escape 字面匹配，限制条目与长度，拒绝嵌套量词防 ReDoS）。"""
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
        rf"|(?:已|已经)(?:帮|为)(?:您|你)(?:{verbs})"
        rf"|(?:已|已经)(?:(?:帮|为)(?:您|你))?(?:把|将).{{1,20}}(?:{verbs})"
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
        return lambda *args, **kwargs: self._func(obj, *args, **kwargs)


class WriteGuard:
    """无行业硬编码的写操作防幻觉护栏（支持配置扩展写动词与写工具模式）。"""

    def __init__(
        self,
        fallback_reply: Optional[str] = None,
        failed_write_reply: Optional[str] = None,
        unknown_write_reply: Optional[str] = None,
        partial_write_reply: Optional[str] = None,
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
        self._custom_partial_write_reply = (
            partial_write_reply.strip()
            if isinstance(partial_write_reply, str) and partial_write_reply.strip()
            else None
        )
        self.language = _norm_wg_lang(language)
        self.fallback_reply = self.get_fallback_reply(self.language)
        self.failed_write_reply = self.get_failed_write_reply(self.language)
        self.unknown_write_reply = self.get_unknown_write_reply(self.language)
        self.partial_write_reply = self.get_partial_write_reply(self.language)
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
        self.language = _norm_wg_lang(language)
        self.fallback_reply = self.get_fallback_reply(self.language)
        self.failed_write_reply = self.get_failed_write_reply(self.language)
        self.unknown_write_reply = self.get_unknown_write_reply(self.language)
        self.partial_write_reply = self.get_partial_write_reply(self.language)

    def get_fallback_reply(self, language: Optional[str] = None) -> str:
        return self._custom_fallback_reply or DEFAULT_FALLBACK_REPLIES.get(
            _norm_wg_lang(language or self.language), DEFAULT_FALLBACK_REPLY
        )

    def get_failed_write_reply(self, language: Optional[str] = None) -> str:
        return self._custom_failed_write_reply or DEFAULT_FAILED_WRITE_REPLIES.get(
            _norm_wg_lang(language or self.language), DEFAULT_FAILED_WRITE_REPLY
        )

    def get_unknown_write_reply(self, language: Optional[str] = None) -> str:
        return self._custom_unknown_write_reply or DEFAULT_UNKNOWN_WRITE_REPLIES.get(
            _norm_wg_lang(language or self.language), DEFAULT_UNKNOWN_WRITE_REPLY
        )

    def get_partial_write_reply(self, language: Optional[str] = None) -> str:
        return self._custom_partial_write_reply or DEFAULT_PARTIAL_WRITE_REPLIES.get(
            _norm_wg_lang(language or self.language), DEFAULT_PARTIAL_WRITE_REPLY
        )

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
        """判断工具是否属于写操作工具（兼容类/实例调用，保留上游严格词元判定 + 配置扩展）。"""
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
        tokens = _split_tool_name_tokens(name)
        if not tokens:
            return False
        if tokens[0] in _READ_ONLY_LEAD_TOKENS:
            rest = tokens[1:]
            if any(
                (tok in _NON_READ_ONLY_TOKENS and tok not in _READ_SAFE_NOUN_TOKENS)
                for tok in rest
            ):
                return True
            token_pairs = set(zip(rest, rest[1:]))
            if token_pairs & {("stock", "in"), ("stock", "out"), ("check", "out"), ("check", "in")}:
                return True
            return False
        return True

    @staticmethod
    def is_strictly_read_only_tool(
        tool_name: Optional[str],
        annotations: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """受限态（unknown / clarification_only / partial_write）硬门禁（架构减法）：
        绝不依赖工具名启发式猜测！仅允许 ``direct_answer`` 或显式声明
        ``annotations.readOnlyHint is True`` 的权威只读 MCP 工具通过。
        """
        name = (tool_name or "").strip()
        if not name:
            return False
        if name == "direct_answer":
            return True
        return isinstance(annotations, dict) and annotations.get("readOnlyHint") is True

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
        cls,
        raw_result: Any,
        tool_name: Optional[str] = None,
        *,
        is_write: Optional[bool] = None,
    ) -> str:
        """标准化空/None 或 dict 工具返回。

        - 写工具派发后收到空/None/字面量 null 回执时标记 ``executed="unknown"``（绝不伪造确定未执行）；
        - 只读工具空返回标记 ``executed=False``；
        - 原生 dict 使用 ``json.dumps`` 序列化（绝不使用 ``str(dict)``）。
        """
        if cls.is_empty_tool_result(raw_result):
            eff_write = (
                bool(is_write)
                if is_write is not None
                else (cls.is_write_tool(tool_name) if tool_name else True)
            )
            if eff_write:
                payload = {
                    "ok": False,
                    "executed": "unknown",
                    "error": "empty_tool_result",
                    "say": DEFAULT_UNKNOWN_WRITE_REPLY,
                }
            else:
                payload = {
                    "ok": False,
                    "executed": False,
                    "error": "empty_tool_result",
                    "say": "工具调用无返回或连接中断，未获取到结果。",
                }
            if tool_name:
                payload["tool"] = tool_name
            return json.dumps(payload, ensure_ascii=False)
        if isinstance(raw_result, dict):
            return json.dumps(raw_result, ensure_ascii=False)
        return raw_result if isinstance(raw_result, str) else str(raw_result)

    @classmethod
    def classify_tool_result_state(
        cls,
        raw_result: Any,
        *,
        is_write: bool = True,
    ) -> str:
        """严格三态分类工具返回结果。

        返回值：
        - ``"confirmed_success"``：结构化 JSON 明确确认执行成功且无矛盾失败字段；
        - ``"confirmed_not_executed"``：结构化 JSON 明确确认未执行/失败拒绝（如 ``executed=false`` /
          ``ok=false`` / ``success=false`` / 非超时 ``error`` / 失败 ``status``）；
        - ``"unknown"``：显式 ``executed="unknown"``、超时、或写工具派发后缺少权威结构化回执
          （空串/None/非 JSON 文本/空对象 ``{}``/无明确标记对象）。
        """
        if cls.is_empty_tool_result(raw_result):
            return STATE_UNKNOWN if is_write else STATE_CONFIRMED_NOT_EXECUTED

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
            return STATE_UNKNOWN if is_write else STATE_CONFIRMED_NOT_EXECUTED

        has_executed_key = "executed" in parsed
        executed = parsed.get("executed")
        status = str(parsed.get("status") or "").strip().lower()
        err = parsed.get("error")
        err_str = str(err).strip() if err not in (None, "") else ""
        ok_val = parsed.get("ok")
        success_val = parsed.get("success")

        # 1) 非布尔 executed（如 "unknown"/"pending"/None）或递归任意字段命中传输/超时/5xx 信号均优先判 unknown
        if has_executed_key and not isinstance(executed, bool):
            return STATE_UNKNOWN if is_write else STATE_CONFIRMED_NOT_EXECUTED
        if _has_uncertain_signal_recursive(parsed):
            return STATE_UNKNOWN if is_write else STATE_CONFIRMED_NOT_EXECUTED

        # 2) 矛盾回执检测（如 executed=True 但 ok=False / status="error"，或 executed=False 但 ok=True）
        has_pos = (
            executed is True
            or ok_val is True
            or success_val is True
            or status in _EXPLICIT_SUCCESS_STATUSES
        )
        has_neg = (
            executed is False
            or ok_val is False
            or success_val is False
            or (bool(status) and status not in _EXPLICIT_SUCCESS_STATUSES)
            or bool(err_str)
        )
        if has_pos and has_neg:
            return STATE_UNKNOWN if is_write else STATE_CONFIRMED_NOT_EXECUTED

        # 3) 权威成功证据（无任何矛盾失败字段与不确定信号 —— 必须在拒绝状态检查之前判定！）
        if has_pos:
            return STATE_CONFIRMED_SUCCESS

        # 4) 权威拒绝白名单：写工具仅在显式 executed=False 或 (ok=False/success=False 且 status 属于显式业务拒绝白名单)
        #    或显式业务拒绝 status 时才允许归类为 confirmed_not_executed；模糊 status="error"/"failed" 或孤立 error 一律判 unknown
        if executed is False:
            return STATE_CONFIRMED_NOT_EXECUTED
        if status and status not in _EXPLICIT_BUSINESS_REJECT_STATUSES and is_write:
            return STATE_UNKNOWN
        if (
            ok_val is False
            or success_val is False
            or (status and status in _EXPLICIT_BUSINESS_REJECT_STATUSES)
            or (not is_write and status in ("error", "failed", "fail"))
        ):
            return STATE_CONFIRMED_NOT_EXECUTED
        if err_str:
            return STATE_UNKNOWN if is_write else STATE_CONFIRMED_NOT_EXECUTED

        return STATE_UNKNOWN if is_write else STATE_CONFIRMED_NOT_EXECUTED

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
                    raw_prefix = c[max(0, m.start() - 12) : m.start()]
                    prefix = _BENIGN_NEG_PHRASE_RE.sub("", raw_prefix)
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
        """判断文本是否提示重试、宣称确定失败或未执行（用于 unknown 状态防双写拦截）。"""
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
        clarification_only: bool = False,
    ) -> bool:
        """判断是否需要在当前推理层缓冲并校验写操作幻觉：

        - clarification_only：强制武装，防止退回澄清的 LLM 擅自调写或谎报完成；
        - depth == 0：存在非 direct_answer 真实工具且命中写意图时武装；
        - depth > 0：只要本轮存在失败或 unknown 写工具，必须武装（1 个成功工具绝不能覆盖）；
          若本轮全部写工具均已确认成功（无失败、无 unknown）或本轮为非写查询，则 0 延迟不武装。
        """
        if clarification_only:
            return True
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
            tools_hint = f" (available tools: {', '.join(real_names[:10])})" if real_names else ""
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
        return DEFAULT_RAW_TOOL_LEAK_REPLIES.get(_norm_wg_lang(language), DEFAULT_RAW_TOOL_LEAK_REPLIES["zh"])

    @staticmethod
    def get_translation_fail_fallback(language: Optional[str] = None) -> str:
        return DEFAULT_TRANSLATION_FAIL_REPLIES.get(_norm_wg_lang(language), DEFAULT_TRANSLATION_FAIL_REPLIES["en"])

    @staticmethod
    def build_raw_tool_leak_retry_system_message(
        functions: Optional[List[Dict[str, Any]]] = None,
        *,
        language: Optional[str] = None,
    ) -> Dict[str, str]:
        real_names = [
            (f.get("function") or {}).get("name")
            for f in (functions or [])
            if isinstance(f, dict)
            and (f.get("function") or {}).get("name")
            and (f.get("function") or {}).get("name") != "direct_answer"
        ]
        if _norm_wg_lang(language) == "en":
            tools_hint = f" Available tools: {', '.join(real_names[:10])}." if real_names else ""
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
