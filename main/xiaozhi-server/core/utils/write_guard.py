# -*- coding: utf-8 -*-
"""写操作防幻觉护栏（WriteGuard）。

面向小参数本地模型（如 4B）在 function_call 模式下的两类典型幻觉：
1. depth == 0：用户发出写操作意图（出库/入库/删除/提交/下单等）时，模型未调用任何真实工具，
   却在 direct_answer 或纯文本里口头谎称「已记录/已出库/已完成」；
2. depth > 0：本轮调用了写工具，但工具返回 None/空/连接中断/ok=false/executed=false，
   模型在二次推理中依然口头谎报「已为您出库/已完成」。

设计原则：
- 非写查询（纯问答、库存查询、检索、闲聊）以及写工具已确认成功（executed=true）的后续回复
  均不缓冲，0 延迟开销；
- 对 None/空/字面量 "None"/"null" 的工具返回显式标准化为结构化错误文本，绝不把空结果喂给模型；
- 不误杀合理的追问（如「请问要出库什么？」）与否定句（如「未执行/没有记录」）。
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

_WRITE_INTENT_RE = re.compile(
    r"(?:出库|入库|领用|移库|搬移|扣减|补货|退库|退货|"
    r"下单|购买|预订|预约|删除|移除|新增|添加|创建|修改|更新|"
    r"提交|办理|登记|记录|保存|发货|收货|转账|支付|扣款|删掉|去掉)"
    r"|\b(?:stock\s*(?:out|in)|check\s*(?:out|in)|create|delete|remove|"
    r"update|submit|order|book|record|save|transfer|deduct|restock)\b",
    re.IGNORECASE,
)

# 写工具 / 只读工具名模式（与 mcp_endpoint_handler 保持一致，无行业词表硬编码）
_WRITE_TOOL_NAME_RE = re.compile(
    r"stock_in|stock_out|move_|transfer|adjust|delete|remove|update|create|"
    r"submit|order|book|cancel|mutate|write|set_|add_|dispatch|consume|restock",
    re.IGNORECASE,
)
_READ_ONLY_TOOL_NAME_RE = re.compile(
    r"^(?:query_|search|resolve_|get_|list_|find_|describe_|read_|fetch_|lookup_|check_)",
    re.IGNORECASE,
)

# 正向宣称已完成写操作的模式（排除「未/没/没有/尚未/无法/不能」等否定前缀）
_WRITE_ACTION_NOUN = (
    r"出库|入库|移库|领用|扣减|补货|退库|退货|记录|登记|提交|保存|"
    r"创建|添加|新增|删除|移除|修改|更新|下单|预订|预约|发货|收货|转账|支付"
)
_FALSE_WRITE_CLAIM_RE = re.compile(
    rf"(?<!未)(?<!没)(?<!没有)(?<!尚未)(?<!不)(?:已|已经)(?:成功)?(?:{_WRITE_ACTION_NOUN})"
    rf"|(?<!未)(?<!没)(?<!没有)(?<!尚未)(?:已|已经)(?:帮|为)您(?:{_WRITE_ACTION_NOUN}|办理|完成|处理|执行)"
    rf"|(?<!未)(?<!没)(?<!没有)(?<!尚未)(?:已|已经)(?:(?:帮|为)您)?(?:把|将).{{1,16}}(?:{_WRITE_ACTION_NOUN})"
    rf"|(?:{_WRITE_ACTION_NOUN}|操作)(?:操作)?(?:已记录|已登记|已完成|已提交|已执行|成功)"
    rf"|(?<!未)(?<!没)(?<!没有)(?<!尚未)(?:已|已经)(?:完成|办理)(?:{_WRITE_ACTION_NOUN}|操作)"
    r"|(?<!not\s)\b(?:successfully\s+(?:recorded|created|deleted|updated|submitted|"
    r"booked|ordered|saved|checked\s+out|stocked\s+out|stocked\s+in)|"
    r"(?:has|have)\s+been\s+(?:recorded|created|deleted|updated|submitted|booked|ordered|"
    r"saved|checked\s+out|stocked\s+out|stocked\s+in)|"
    r"(?:i\s+have|i've)\s+(?:recorded|created|deleted|updated|submitted|booked|ordered|"
    r"saved|checked\s+out|stocked\s+out|stocked\s+in|deducted|restocked))\b",
    re.IGNORECASE,
)

DEFAULT_FALLBACK_REPLY = "抱歉，系统没有执行该操作，请再说明一次具体对象和数量。"
DEFAULT_FAILED_WRITE_REPLY = "抱歉，操作未能执行成功，请稍后重试。"

DEFAULT_FALLBACK_REPLIES = {
    "zh": DEFAULT_FALLBACK_REPLY,
    "en": "Sorry, that action was not executed. Please repeat the specific item and quantity.",
}
DEFAULT_FAILED_WRITE_REPLIES = {
    "zh": DEFAULT_FAILED_WRITE_REPLY,
    "en": "Sorry, the action could not be completed. Please try again later.",
}

DEFAULT_RAW_TOOL_LEAK_REPLIES = {
    "zh": "抱歉，刚才没处理好，请再说一遍。",
    "en": "Sorry, I couldn't complete that request just now. Please try again.",
}

# 畸形/裸 JSON 工具调用泄漏判定（覆盖大小写、缺引号、缺下划线及 <tool_call> 标签）
# 典型样本：{"functionname": "querystock, arguments": {"product_name": "M4"}}
_RAW_TOOL_CALL_LEAK_RE = re.compile(
    r"(?:"
    r"<tool_call\b"
    r"|\{\s*[\"']?function_?\s*name[\"']?\s*[:=]"
    r"|\{\s*[\"']?tool_?\s*name[\"']?\s*[:=]"
    r"|\{\s*[\"']?name[\"']?\s*[:=][^}]{0,120}\b(?:arguments?|args|params|parameters)\b[\"']?\s*[:=]"
    r"|\{\s*[\"']?tool[\"']?\s*[:=][^}]{0,120}\b(?:arguments?|args|params|parameters)\b[\"']?\s*[:=]"
    r"|\{\s*[\"']?function[\"']?\s*[:=]\s*\{"
    r"|\{\s*[\"']?type[\"']?\s*[:=]\s*[\"']function[\"']"
    r"|\{\s*[\"']?arguments?[\"']?\s*[:=]\s*\{"
    r")",
    re.IGNORECASE | re.DOTALL,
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


def _compile_extra_pattern(raw: Any) -> Optional[re.Pattern]:
    """将可选的字符串列表或正则片段编译为大小写不敏感正则（非法正则自动降级字面转义）。"""
    if not raw:
        return None
    items: List[str] = []
    if isinstance(raw, str):
        text = raw.strip()
        if text:
            items.append(text)
    elif isinstance(raw, (list, tuple, set)):
        for entry in raw:
            if isinstance(entry, str) and entry.strip():
                items.append(entry.strip())
    if not items:
        return None
    parts: List[str] = []
    for item in items:
        try:
            re.compile(item)
            parts.append(f"(?:{item})")
        except re.error:
            parts.append(re.escape(item))
    try:
        return re.compile("|".join(parts), re.IGNORECASE)
    except re.error:
        return re.compile("|".join(re.escape(i) for i in items), re.IGNORECASE)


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
        self.language = _norm_wg_lang(language)
        self.fallback_reply = self.get_fallback_reply(self.language)
        self.failed_write_reply = self.get_failed_write_reply(self.language)
        self._extra_write_intent_re = _compile_extra_pattern(write_intent_extra_verbs)
        self._extra_write_tool_re = _compile_extra_pattern(write_tool_extra_patterns)

    def set_language(self, language: Optional[str]) -> None:
        """切换 WriteGuard 兜底提示语种（不覆盖显式自定义的 fallback 文案）。"""
        self.language = _norm_wg_lang(language)
        self.fallback_reply = self.get_fallback_reply(self.language)
        self.failed_write_reply = self.get_failed_write_reply(self.language)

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
    def is_write_tool(self, tool_name: Optional[str]) -> bool:
        """判断工具名是否属于写操作工具（只读工具返回 False，未知工具保守返回 True）。"""
        name = (tool_name or "").strip()
        if not name or name == "direct_answer":
            return False
        extra_re = getattr(self, "_extra_write_tool_re", None) if self is not None else None
        if extra_re and extra_re.search(name):
            return True
        if _WRITE_TOOL_NAME_RE.search(name):
            return True
        if _READ_ONLY_TOOL_NAME_RE.search(name):
            return False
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
    def classify_tool_result_success(cls, raw_result: Any) -> bool:
        """判定单次工具调用是否确认执行成功。

        - None / 空串 / "None" / "null" -> False
        - JSON dict：
          - executed is True -> True
          - executed is False 或 executed == "unknown" -> False
          - ok is False -> False
          - 存在非空 error 或 status in ("error", "failed", "interrupted", "timeout") -> False
          - 其它非空 JSON dict -> True
        - 非空非 JSON 文本 -> True
        """
        if cls.is_empty_tool_result(raw_result):
            return False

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

        if isinstance(parsed, dict):
            if parsed.get("executed") is True:
                return True
            if parsed.get("executed") is False or parsed.get("executed") == "unknown":
                return False
            if parsed.get("ok") is False:
                return False
            if parsed.get("error"):
                return False
            status = str(parsed.get("status") or "").strip().lower()
            if status in ("error", "failed", "interrupted", "timeout"):
                return False
            return True

        return True

    @staticmethod
    def is_false_write_claim(text: Optional[str]) -> bool:
        """判断回复文本是否在宣称写操作已成功完成（用于拦截未调工具或工具失败后的幻觉）。"""
        if not text or not isinstance(text, str):
            return False
        return bool(_FALSE_WRITE_CLAIM_RE.search(text))

    claims_write_success = is_false_write_claim

    def should_arm(
        self,
        depth: int,
        query: Optional[str],
        functions: Optional[List[Dict[str, Any]]],
        *,
        turn_write_intent: bool = False,
        turn_write_tool_succeeded: bool = False,
        turn_write_tool_failed: bool = False,
    ) -> bool:
        """判断是否需要在当前推理层缓冲并校验写操作幻觉：

        - depth == 0：存在非 direct_answer 真实工具且命中写意图时武装；
        - depth > 0：仅当本轮尚未有任何写工具确认执行成功，且本轮有写意图或写工具调用失败时武装；
          若写工具已确认成功（turn_write_tool_succeeded=True）或本轮为非写查询，则 0 延迟不武装。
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

        if turn_write_tool_succeeded:
            return False
        return bool(turn_write_intent or turn_write_tool_failed)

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
