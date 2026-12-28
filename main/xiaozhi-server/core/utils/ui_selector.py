# -*- coding: utf-8 -*-
"""通用选单状态机辅助（Route 1 语音序号 + Route 2 设备 ui_selector 协议）。

零行业硬编码：
- 仅依赖纯句法剥离判断用户话语是否已显式指定目标；
- 消费通用 MCP 澄清契约（ok=false, say_kind="ask", data.candidates）；
- 通过 fire-and-forget 设备 MCP 工具 self.ui.show_options / self.ui.dismiss_options
  驱动支持 features.ui_selector 的设备；
- 文案通过 SelectionPrompts 集中管理，为后续多语言锁定预留干净扩展位。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

SELECTION_TTL_SEC = 90.0
DEFAULT_UI_SELECTOR_TIMEOUT_SEC = 45
MAX_SELECTION_OPTIONS = 5

# ---------------------------------------------------------------------------
# 文案模板（为后续会话级语言锁定预留扩展位）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SelectionPrompts:
    cancel_label: str = "取消"
    cancelled_reply: str = "好的，已取消。"
    default_title: str = "请选择"
    default_action_word: str = "操作"
    default_exec_ok: str = "操作已完成。"
    default_exec_fail: str = "操作未执行，请检查信息。"
    ordinal_prefixes: Tuple[str, ...] = ("第一个", "第二个", "第三个", "第四个", "第五个")
    list_sep: str = "；"
    single_screen_tmpl: str = "找到候选：{label}。确认{action}{qty_suffix}请点击屏幕或说确认。"
    single_voice_tmpl: str = "找到候选：{label}。确认{action}{qty_suffix}请说确认，取消请说取消。"
    multi_screen_tmpl: str = "有 {count} 个选项：{listed}。请在屏幕上选择，或者直接说第几个。"
    multi_voice_tmpl: str = "有 {count} 个选项：{listed}。请问要{action}{qty_suffix}第几个？"
    qty_suffix_tmpl: str = " {qty} 件"


DEFAULT_SELECTION_PROMPTS: Dict[str, SelectionPrompts] = {
    "zh": SelectionPrompts(),
    "en": SelectionPrompts(
        cancel_label="Cancel",
        cancelled_reply="Okay, cancelled.",
        default_title="Select an option",
        default_action_word="proceed",
        default_exec_ok="Done.",
        default_exec_fail="Action was not executed. Please check the details.",
        ordinal_prefixes=("First", "Second", "Third", "Fourth", "Fifth"),
        list_sep="; ",
        single_screen_tmpl="Found: {label}. Tap the screen or say confirm to {action}{qty_suffix}.",
        single_voice_tmpl="Found: {label}. Say confirm to {action}{qty_suffix}, or say cancel.",
        multi_screen_tmpl="There are {count} options: {listed}. Select on screen or say the number.",
        multi_voice_tmpl="There are {count} options: {listed}. Which one would you like to {action}{qty_suffix}?",
        qty_suffix_tmpl=" ({qty})",
    ),
}


def get_selection_prompts(
    lang: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> SelectionPrompts:
    """按语言代码获取选单文案，支持配置项局部覆盖。"""
    key = (lang or "zh").strip().lower().split("-")[0].split("_")[0]
    base = DEFAULT_SELECTION_PROMPTS.get(key, DEFAULT_SELECTION_PROMPTS["zh"])
    if not isinstance(overrides, dict) or not overrides:
        return base
    valid_fields = set(SelectionPrompts.__dataclass_fields__.keys())
    merged = {f: getattr(base, f) for f in valid_fields}
    for k, v in overrides.items():
        if k in valid_fields and v is not None:
            merged[k] = tuple(v) if k == "ordinal_prefixes" and isinstance(v, list) else v
    return SelectionPrompts(**merged)


# ---------------------------------------------------------------------------
# 选单回复解析（取消 / 序号 / 单项确认 / 唯一关键词匹配）
# ---------------------------------------------------------------------------
_SELECT_CANCEL_RE = re.compile(
    r"^(?:(?:取消|算了|不要了|不用了|退出|退出选择|不选了|都不选|先不用|不用了谢谢|"
    r"不用(?:出库|入库|操作|执行|下单|提交|删除)|别(?:出库|入库|操作|执行|下单|提交|删除)|"
    r"cancel|never\s*mind|no\s*thanks|stop|abort)[吧啊呢啦呀哦]?)+$",
    re.IGNORECASE,
)
_SELECT_CONFIRM_RE = re.compile(
    r"^(?:是|是的|对|对的|确认|确定|好的|好|行|可以|就这个|就是这个|执行|继续|"
    r"出库|入库|提交|下单|删除|yes|yeah|yep|ok|okay|confirm|sure)[。！!？?.]*$",
    re.IGNORECASE,
)

_ORDINAL_MAP: Dict[str, int] = {
    "一": 0, "1": 0, "幺": 0, "首": 0, "first": 0, "1st": 0, "one": 0,
    "二": 1, "两": 1, "2": 1, "second": 1, "2nd": 1, "two": 1,
    "三": 2, "3": 2, "third": 2, "3rd": 2, "three": 2,
    "四": 3, "4": 3, "fourth": 3, "4th": 3, "four": 3,
    "五": 4, "5": 4, "fifth": 4, "5th": 4, "five": 4,
}
_CN_QTY_MAP: Dict[str, int] = {
    "一": 1, "幺": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}

_SELECT_ORDINAL_RE = re.compile(
    r"(?:第|选|要|拿|来|点|挑|出库|入库|执行)?\s*([一二两三四五12345])\s*(?:个|号|项|种|款|条|位)"
    r"|(?:选|要|第|option|number|no\.?|#)\s*([一二两三四五12345])(?:[。！!？?吧啊呢啦]?$)"
    r"|\b(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)\b",
    re.IGNORECASE,
)

_KEYWORD_PREFIX_RE = re.compile(
    r"^(?:那就|就选|我要|给我|帮我|请|选|要|拿|出库|入库|领用|执行|删除|提交|下单)"
)
_KEYWORD_SUFFIX_RE = re.compile(r"(?:吧|啊|呢|啦|好了|那个|这个)+$")

# ---------------------------------------------------------------------------
# 纯句法目标剥离（零行业关键词硬编码）
# ---------------------------------------------------------------------------
_UNIT_CLASSIFIERS = (
    r"个|件|包|套|台|根|米|盒|箱|只|颗|片|把|卷|瓶|桶|张|份|批|组|条|块|支|次|下|项|笔|单"
)
# 仅剥离「数词 + 量词」组合，避免误伤独立型号数字（如 6204、M4、F1-02）
_QTY_WITH_UNIT_RE = re.compile(
    rf"(?:\d{{1,4}}|[一幺二两三四五六七八九十百千半几]+)\s*(?:{_UNIT_CLASSIFIERS})"
)
# 通用多字动作词（避免单字误伤名词内部字符）
_GENERIC_ACTION_VERBS_ZH = (
    r"出库|入库|领用|移库|搬移|扣减|补货|退库|退货|盘点|调整|"
    r"下单|购买|预订|预约|取消|删除|移除|新增|添加|创建|修改|更新|"
    r"提交|办理|登记|记录|确认|执行|打开|关闭|启动|停止|发送|保存|发货|收货"
)
_ACTION_WITH_OPTIONAL_ADV_RE = re.compile(
    rf"(?:先|再|就)?(?:{_GENERIC_ACTION_VERBS_ZH})"
)
_ACTION_EN_RE = re.compile(
    r"\b(?:stock\s*(?:out|in)|check\s*(?:out|in)|take|remove|delete|order|add|"
    r"create|update|submit|confirm|book|buy|cancel|open|close|start|stop|send|save)\b",
    re.IGNORECASE,
)
_QTY_EN_RE = re.compile(
    r"\b(?:\d{1,4}\s*(?:pcs?|pieces?|units?|items?|sets?|boxes?)|"
    r"one|two|three|four|five|six|seven|eight|nine|ten|a|an|some)\b",
    re.IGNORECASE,
)
_START_FILLER_ZH_RE = re.compile(
    r"^(?:嗯|呃|额|啊|哦|好|好的|行|那就|请帮我|麻烦|帮我|给我|替我|我要|我想|请|把|将|拿|取|来|要)"
)
_DEMONSTRATIVE_ZH_RE = re.compile(
    r"(?:刚才查的|刚才那个|刚才这个|刚才的|刚刚的|上面的|前面说的|前面那个|"
    r"这个|那个|这些|那些|它们|一下|一点|一些)"
)
_DEMONSTRATIVE_EN_RE = re.compile(
    r"\b(?:please|just|this|that|these|those|it|them|one|the)\b",
    re.IGNORECASE,
)
_TRAILING_PARTICLE_ZH_RE = re.compile(
    r"(?:好不好|行不行|可以吗|行吗|好吗|了吧|吧|啊|呀|呢|啦|嘛|呗|哦|喔|哈|咯|了|的)+$"
)
_PUNCT_WS_RE = re.compile(r"[\s，,。！!？?~～、；;：:\"“”'‘’()（）【】\[\]]+")


def extract_qty_from_utterance(text: str) -> int:
    """从自然语言话语中提取正整数数量，未提及则返回 1。"""
    if not text:
        return 1
    m = re.search(rf"(\d{{1,4}})\s*(?:{_UNIT_CLASSIFIERS})?", text)
    if m:
        try:
            v = int(m.group(1))
            if v > 0:
                return v
        except ValueError:
            pass
    m2 = re.search(rf"([一幺二两三四五六七八九十])\s*(?:{_UNIT_CLASSIFIERS})", text)
    if m2 and m2.group(1) in _CN_QTY_MAP:
        return _CN_QTY_MAP[m2.group(1)]
    return 1


def strip_syntax_to_target(query: str) -> str:
    """纯句法剥离：去除语气词、通用动作词、数词+量词、指代词及标点，返回剩余目标文本。"""
    if not query:
        return ""
    s = query.strip().lower()

    # 1) 反复剥离句首礼貌语/引语前缀（避免贪婪吞掉名词内部字）
    while True:
        new_s = _START_FILLER_ZH_RE.sub("", s).lstrip()
        if new_s == s:
            break
        s = new_s

    # 2) 剥离指代词与英文虚词/动作词/数量词
    s = _DEMONSTRATIVE_ZH_RE.sub(" ", s)
    s = _ACTION_WITH_OPTIONAL_ADV_RE.sub(" ", s)
    s = _ACTION_EN_RE.sub(" ", s)
    s = _QTY_WITH_UNIT_RE.sub(" ", s)
    s = _QTY_EN_RE.sub(" ", s)
    s = _DEMONSTRATIVE_EN_RE.sub(" ", s)

    # 3) 清理标点与空白，并剥离句尾语气助词和残留指代字「它」
    s = _PUNCT_WS_RE.sub("", s)
    s = _TRAILING_PARTICLE_ZH_RE.sub("", s)
    # 剥离完动作词后，可能暴露出原本位于动作词之前的残留连接词/指代词
    while True:
        new_s = _START_FILLER_ZH_RE.sub("", s)
        if new_s == s:
            break
        s = new_s
    s = _TRAILING_PARTICLE_ZH_RE.sub("", s)
    if s == "它":
        s = ""
    return s


def has_explicit_target(query: str, min_chars: int = 2) -> bool:
    """纯句法判断是否显式指定了目标对象：剥离后剩余有效字符数 >= min_chars 返回 True。"""
    return len(strip_syntax_to_target(query)) >= min_chars


def parse_selection_reply(
    query: str, options: List[Dict[str, Any]]
) -> Optional[Tuple[str, Optional[int]]]:
    """解析用户对当前候选列表的回复。

    返回：
    - ``("cancel", None)``：用户取消选择
    - ``("select", idx)``：命中候选索引（0-based）
    - ``None``：与当前选单无关（应视为新话题交由 LLM 处理）
    """
    if not query or not options:
        return None
    q = query.strip()
    q_clean = re.sub(r"[\s，,。！!？?~～]+", "", q)
    if not q_clean:
        return None

    if _SELECT_CANCEL_RE.match(q_clean) or _SELECT_CANCEL_RE.match(q):
        return ("cancel", None)

    if "前者" in q_clean or "最前面" in q_clean or "开头那个" in q_clean:
        return ("select", 0)
    if "后者" in q_clean and len(options) >= 2:
        return ("select", 1)
    if "最后一个" in q_clean or "最后那个" in q_clean:
        return ("select", len(options) - 1)

    m = _SELECT_ORDINAL_RE.search(q_clean) or _SELECT_ORDINAL_RE.search(q)
    if m:
        tok = (m.group(1) or m.group(2) or m.group(3) or "").lower()
        idx = _ORDINAL_MAP.get(tok)
        if idx is not None and 0 <= idx < len(options):
            return ("select", idx)

    if len(options) == 1 and (
        _SELECT_CONFIRM_RE.match(q_clean) or _SELECT_CONFIRM_RE.match(q)
    ):
        return ("select", 0)

    # 唯一关键词直选：如候选是「选项A」「选项B」，用户只说其中唯一命中的名称片段或编码
    if len(q_clean) >= 2:
        q_core = q_clean.lower()
        while True:
            nxt = _KEYWORD_PREFIX_RE.sub("", q_core)
            if nxt == q_core:
                break
            q_core = nxt
        q_core = _KEYWORD_SUFFIX_RE.sub("", q_core)
        if len(q_core) >= 2:
            matched = []
            for i, opt in enumerate(options):
                lbl = str(opt.get("label") or "").lower().replace(" ", "")
                code = str(opt.get("sku") or opt.get("id") or "").lower().replace("-", "")
                if q_core in lbl or (code and q_core in code):
                    matched.append(i)
            if len(matched) == 1:
                return ("select", matched[0])

    return None


def _sanitize_ascii_detail(raw: str, fallback: str = "") -> str:
    """将副标题过滤为可打印 ASCII，兼容设备端 16px ASCII 字体显示。"""
    cleaned = "".join(ch for ch in (raw or "") if 0x20 <= ord(ch) <= 0x7E).strip(" |·-")
    if cleaned:
        return cleaned
    return "".join(ch for ch in (fallback or "") if 0x20 <= ord(ch) <= 0x7E).strip(" |·-")


def format_selection_prompt(
    sel: Dict[str, Any],
    *,
    has_screen_ui: bool = False,
    prompts: Optional[SelectionPrompts] = None,
) -> str:
    """格式化语音播报的选单提示文案（支持多语言 prompts 扩展位）。"""
    p = prompts or get_selection_prompts()
    opts = (sel.get("options") or [])[:MAX_SELECTION_OPTIONS]
    if not opts:
        return p.default_title

    action_word = sel.get("action_label") or p.default_action_word
    qty = (sel.get("base_args") or {}).get("quantity")
    qty_suffix = p.qty_suffix_tmpl.format(qty=qty) if qty else ""

    if len(opts) == 1:
        tmpl = p.single_screen_tmpl if has_screen_ui else p.single_voice_tmpl
        return tmpl.format(
            label=opts[0].get("label", ""),
            action=action_word,
            qty_suffix=qty_suffix,
        )

    parts = []
    for i, opt in enumerate(opts):
        prefix = p.ordinal_prefixes[i] if i < len(p.ordinal_prefixes) else f"第{i + 1}个"
        parts.append(f"{prefix}，{opt.get('label', '')}" if p.list_sep == "；" else f"{prefix}: {opt.get('label', '')}")
    listed = p.list_sep.join(parts)
    tmpl = p.multi_screen_tmpl if has_screen_ui else p.multi_voice_tmpl
    return tmpl.format(
        count=len(opts),
        listed=listed,
        action=action_word,
        qty_suffix=qty_suffix,
    )


def build_ui_options_payload(
    sel: Dict[str, Any],
    *,
    prompts: Optional[SelectionPrompts] = None,
    timeout_sec: int = DEFAULT_UI_SELECTOR_TIMEOUT_SEC,
) -> Dict[str, Any]:
    """构造设备端 self.ui.show_options 工具调用参数（含可选 cancel_label）。"""
    p = prompts or get_selection_prompts()
    opts_out = []
    for o in (sel.get("options") or [])[:MAX_SELECTION_OPTIONS]:
        raw_det = str(o.get("detail") or o.get("sku") or o.get("id") or "")
        fallback_code = str(o.get("sku") or o.get("id") or "")
        opts_out.append(
            {
                "label": str(o.get("label") or ""),
                "detail": _sanitize_ascii_detail(raw_det, fallback=fallback_code),
            }
        )

    title = str(sel.get("title") or "").strip()
    if not title:
        action_word = sel.get("action_label")
        base_title = f"选择{action_word}" if (action_word and p.cancel_label == "取消") else (action_word or p.default_title)
        qty = (sel.get("base_args") or {}).get("quantity")
        title = f"{base_title} x{qty}" if qty else base_title

    cancel_label = sel.get("cancel_label") or p.cancel_label
    return {
        "id": sel["id"],
        "title": title,
        "options": json.dumps(opts_out, ensure_ascii=False),
        "timeout_sec": int(timeout_sec),
        "cancel_label": cancel_label,
    }


def _candidate_to_option(c: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """从通用 MCP 候选对象提取标准选项 dict。"""
    if not isinstance(c, dict):
        return None
    label = str(c.get("label") or c.get("name") or c.get("title") or "").strip()
    if not label:
        return None
    code = str(c.get("sku") or c.get("id") or c.get("code") or "").strip()
    detail = str(c.get("detail") or "").strip()
    if not detail:
        parts = []
        qty = c.get("stock")
        if qty is None:
            qty = c.get("quantity", c.get("qty"))
        if qty is not None:
            unit = str(c.get("unit") or "").strip()
            parts.append(f"{qty}{unit}")
        loc = str(c.get("location") or "").strip()
        if loc:
            parts.append(loc)
        if not parts and code:
            parts.append(code)
        detail = " | ".join(parts)
    opt: Dict[str, Any] = {"label": label, "sku": code, "detail": detail}
    if isinstance(c.get("args"), dict):
        opt["args"] = dict(c["args"])
    if "value" in c:
        opt["value"] = c["value"]
    return opt


def extract_candidates_from_tool_result(
    tool_name: str,
    tool_args: Dict[str, Any],
    raw_result: Any,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """从通用 MCP 工具返回中提取：
    1) ``ask_spec``：当满足 ``ok=false, say_kind="ask", data.candidates`` 契约时返回待建选单信息；
    2) ``recent_items``：当工具成功返回对象/列表数据时，提取最近查询对象列表供后续消歧。
    """
    if isinstance(raw_result, str):
        try:
            d = json.loads(raw_result)
        except Exception:
            return None, []
    elif isinstance(raw_result, dict):
        d = raw_result
    else:
        return None, []

    if not isinstance(d, dict):
        return None, []

    data = d.get("data")
    ask_spec = None

    # 1) 通用 MCP 澄清契约：ok=false, say_kind="ask", data.candidates
    cands = data.get("candidates") if isinstance(data, dict) else None
    if (
        d.get("ok") is False
        and d.get("say_kind") == "ask"
        and isinstance(cands, list)
        and len(cands) >= 1
    ):
        opts = []
        for c in cands[:MAX_SELECTION_OPTIONS]:
            opt = _candidate_to_option(c)
            if opt is not None:
                opts.append(opt)
        if opts:
            ask_spec = {
                "action": tool_name,
                "base_args": dict(tool_args or {}),
                "options": opts,
                "select_param": data.get("select_param") if isinstance(data, dict) else None,
                "title": data.get("title") if isinstance(data, dict) else None,
                "action_label": data.get("action_label") if isinstance(data, dict) else None,
                "cancel_label": data.get("cancel_label") if isinstance(data, dict) else None,
            }

    # 2) 成功返回的对象/列表记录为最近候选（用于下轮模糊指令消歧）
    recent_items: List[Dict[str, Any]] = []
    if d.get("ok") is True and data is not None:
        seen = set()
        raw_items: List[Dict[str, Any]] = []
        if isinstance(data, list):
            raw_items = [it for it in data[:MAX_SELECTION_OPTIONS] if isinstance(it, dict)]
        elif isinstance(data, dict):
            # 列表容器字段
            list_found = False
            for key in ("items", "results", "records", "candidates", "materials", "options"):
                if isinstance(data.get(key), list):
                    raw_items = [
                        it for it in data[key][:MAX_SELECTION_OPTIONS] if isinstance(it, dict)
                    ]
                    list_found = True
                    break
            # 单对象结果（含 name/label/title）
            if not list_found and (data.get("name") or data.get("label") or data.get("title")):
                item_copy = dict(data)
                locs = data.get("locations")
                if not item_copy.get("location") and isinstance(locs, list) and locs:
                    first_loc = locs[0]
                    if isinstance(first_loc, dict) and first_loc.get("location"):
                        item_copy["location"] = first_loc["location"]
                raw_items = [item_copy]

        for it in raw_items:
            opt = _candidate_to_option(it)
            if opt and opt["label"] not in seen:
                seen.add(opt["label"])
                recent_items.append(opt)

    return ask_spec, recent_items


def format_tool_exec_reply(
    raw_result: Any,
    *,
    prompts: Optional[SelectionPrompts] = None,
) -> str:
    """通用 MCP 工具执行结果播报格式化：优先复用工具返回的自然语言字段（零幻觉、零行业硬编码）。"""
    p = prompts or get_selection_prompts()
    if raw_result is None:
        return p.default_exec_ok

    parsed = None
    if isinstance(raw_result, dict):
        parsed = raw_result
    elif isinstance(raw_result, str):
        stripped = raw_result.strip()
        if not stripped:
            return p.default_exec_ok
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                parsed = obj
            else:
                return stripped
        except Exception:
            return stripped
    else:
        return str(raw_result)

    for key in ("say", "message", "msg", "text"):
        val = parsed.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()

    if parsed.get("ok") is False or parsed.get("executed") is False:
        err = parsed.get("error")
        if isinstance(err, str) and err.strip():
            return err.strip()
        return p.default_exec_fail

    return p.default_exec_ok
