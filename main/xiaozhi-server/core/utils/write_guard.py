# -*- coding: utf-8 -*-
"""写操作防幻觉护栏（WriteGuard）。

面向小参数本地模型（如 4B）在 function_call 模式下的典型幻觉：
用户发出写操作意图（出库/入库/删除/提交/下单等）时，模型未调用任何真实工具，
却在 direct_answer 或纯文本里口头谎称「已记录/已出库/已完成」。

设计原则：
- 仅在 depth == 0、存在真实工具且用户话语命中写意图时启用缓冲；
- 非写查询（纯问答、库存查询、检索、闲聊）完全不缓冲，0 延迟开销；
- 不误杀合理的追问（如「请问要出库什么？」）与否定句（如「未执行/没有记录」）。
"""

from __future__ import annotations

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

# 正向宣称已完成写操作的模式（排除「未/没/没有/尚未/无法/不能」等否定前缀）
_WRITE_ACTION_NOUN = (
    r"出库|入库|移库|领用|扣减|补货|退库|退货|记录|登记|提交|保存|"
    r"创建|添加|新增|删除|移除|修改|更新|下单|预订|预约|发货|收货|转账|支付"
)
_FALSE_WRITE_CLAIM_RE = re.compile(
    rf"(?<!未)(?<!没)(?<!没有)(?<!尚未)(?<!不)(?:已|已经)(?:成功)?(?:{_WRITE_ACTION_NOUN})"
    rf"|(?<!未)(?<!没)(?<!没有)(?<!尚未)(?:已|已经)(?:帮|为)您(?:{_WRITE_ACTION_NOUN}|办理|完成|处理|执行)"
    rf"|(?:{_WRITE_ACTION_NOUN}|操作)(?:操作)?(?:已记录|已登记|已完成|已提交|已执行|成功)"
    rf"|(?<!未)(?<!没)(?<!没有)(?<!尚未)(?:已|已经)(?:完成|办理)(?:{_WRITE_ACTION_NOUN}|操作)"
    r"|(?<!not\s)\b(?:successfully\s+(?:recorded|created|deleted|updated|submitted|"
    r"booked|ordered|saved|checked\s+out|stocked\s+out|stocked\s+in)|"
    r"has\s+been\s+(?:recorded|created|deleted|updated|submitted|booked|ordered|"
    r"saved|checked\s+out|stocked\s+out|stocked\s+in))\b",
    re.IGNORECASE,
)

DEFAULT_FALLBACK_REPLY = "抱歉，系统没有执行该操作，请再说明一次具体对象和数量。"


class WriteGuard:
    """无行业硬编码的写操作防幻觉护栏。"""

    def __init__(self, fallback_reply: Optional[str] = None):
        self.fallback_reply = (fallback_reply or DEFAULT_FALLBACK_REPLY).strip()

    @staticmethod
    def is_write_intent(query: Optional[str]) -> bool:
        """判断用户输入是否包含写操作意图。"""
        if not query or not isinstance(query, str):
            return False
        return bool(_WRITE_INTENT_RE.search(query))

    @staticmethod
    def is_false_write_claim(text: Optional[str]) -> bool:
        """判断未调用真实工具时的回复文本是否在谎称写操作已完成。"""
        if not text or not isinstance(text, str):
            return False
        return bool(_FALSE_WRITE_CLAIM_RE.search(text))

    def should_arm(
        self,
        depth: int,
        query: Optional[str],
        functions: Optional[List[Dict[str, Any]]],
    ) -> bool:
        """仅在 depth==0、存在至少一个非 direct_answer 真实工具且命中写意图时武装。"""
        if depth != 0 or not query or not functions:
            return False
        has_real_tool = any(
            (f.get("function") or {}).get("name") != "direct_answer"
            for f in functions
            if isinstance(f, dict)
        )
        if not has_real_tool:
            return False
        return self.is_write_intent(query)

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
    ) -> Dict[str, str]:
        """构造通用纠偏系统提示（动态列出当前可用真实工具名，无行业硬编码）。"""
        real_names = [
            (f.get("function") or {}).get("name")
            for f in (functions or [])
            if isinstance(f, dict)
            and (f.get("function") or {}).get("name")
            and (f.get("function") or {}).get("name") != "direct_answer"
        ]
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
