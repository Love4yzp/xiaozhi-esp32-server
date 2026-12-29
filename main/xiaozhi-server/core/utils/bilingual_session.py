# -*- coding: utf-8 -*-
"""会话级中英双语自动锁定状态机（0 显存开销）。

挂在单个 ``ConnectionHandler`` 实例上（绝不修改跨连接共享的 ``asr.language``）：
- ``mode``：``"auto"``（首句未锁定，零热词） -> ``"zh"`` 或 ``"en"``（锁定整场）；
- 显式语音切换口令拥有最高优先级，锁定前后随时可双向热切换；
- 首句自动判定结合 OVS ASR 返回的 ``language`` 字段与文本脚本统计，
  跳过 ``<d>...</d>`` / ``<f>...</f>`` 视觉唤醒标签与单个短词/纯型号（如 ``M4``、``OK``）；
- 锁定/切换后统一驱动 OVS ASR ``config`` 帧、TTS 语言、系统 Prompt 语种指令、
  以及 ``SelectionPrompts`` / ``WriteGuard`` 语种。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

from core.utils.domain_vocab import (
    DEFAULT_MAX_CONTEXT_CHARS,
    DEFAULT_MAX_CONTEXT_TERMS,
    build_ovs_asr_context,
    clamp_max_context_chars,
    normalize_lang_code,
    parse_client_language,
)

# 视觉唤醒标签：<d>...</d>、<f>...</f>
_VISUAL_WAKEUP_RE = re.compile(r"^\s*<(?:d|f)\b[^>]*>", re.IGNORECASE)

# CJK 汉字与日文假名统计
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_JA_KANA_RE = re.compile(r"[\u3040-\u30ff]")
# 严格简体中文独有高频字（不含任何日本常用汉字，避免误杀 将来 / 把握 等合法日文）
_SIMPLIFIED_ZH_ONLY_RE = re.compile(r"[个库确认请帮这们为您说吗吧经记录该统时间无选项错对还给边么]")
_UNICODE_ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
# 合法使用汉字的语种（绝不能注入 "NEVER output Chinese characters"）
_KANJI_USING_LANGS = frozenset({"ja"})

# 词元提取（保留字母数字混合词元，用于区分纯英文词 vs 纯型号代码 M4 / SKU002）
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*")
_PURE_EN_WORD_RE = re.compile(r"^[A-Za-z]+(?:'[A-Za-z]+)?$")

# 封闭式显式语音切换短句语法（整句锚定，杜绝一切能力/内容问句如 "Can you use English mode offline?" 误切）
_SWITCH_CLAUSE_SPLIT_RE = re.compile(r"[，,；;]+")
_SWITCH_TRAIL_PUNCT_RE = re.compile(r"[\s.。!！?？~～]+$")
_SWITCH_LEAD_PUNCT_RE = re.compile(r"^[\s.。!！?？~～]+")

_EXACT_EN_SWITCH_CLAUSE_RE = re.compile(
    r"^(?:"
    r"(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?"
    r"(?:(?:speak|talk|reply|answer|respond)(?:\s+in)?|(?:switch|change)\s+to|use)\s+english(?:\s+mode)?(?:\s+please)?"
    r"|(?:please\s+)?in\s+english(?:\s+please)?"
    r"|(?:please\s+)?english\s+(?:please|mode)"
    r"|(?:请)?(?:能|可以|能否|能不能)?(?:帮我|给我)?(?:说|讲|用|切|切换|切回|切到|切换到|切成|换成|改为|改成|转成|转到)(?:成|到|为)?(?:英文|英语)(?:模式|回答|回复|聊|对话|吧)?"
    r"|(?:请)?(?:英文|英语)(?:模式|回答|回复)(?:吧)?"
    r")$",
    re.IGNORECASE,
)

_EXACT_ZH_SWITCH_CLAUSE_RE = re.compile(
    r"^(?:"
    r"(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?"
    r"(?:(?:speak|talk|reply|answer|respond)(?:\s+in)?|(?:switch|change)\s+to|use)\s+(?:chinese|mandarin)(?:\s+mode)?(?:\s+please)?"
    r"|(?:please\s+)?in\s+(?:chinese|mandarin)(?:\s+please)?"
    r"|(?:please\s+)?(?:chinese|mandarin)\s+(?:please|mode)"
    r"|(?:请)?(?:能|可以|能否|能不能)?(?:帮我|给我)?(?:说|讲|用|切|切换|切回|切到|切换到|切成|换成|改为|改成|转成|转到)(?:成|到|为)?(?:中文|汉语|普通话)(?:模式|回答|回复|聊|对话|吧)?"
    r"|(?:请)?(?:中文|汉语|普通话)(?:模式|回答|回复)(?:吧)?"
    r")$",
    re.IGNORECASE,
)

_EXACT_NEGATE_EN_CLAUSE_RE = re.compile(
    r"^(?:(?:别|不要|不用|先别)(?:说|讲|用)(?:英文|英语)|(?:don't|do\s+not|stop)\s+(?:speak(?:ing)?|us(?:e|ing))\s+english)$",
    re.IGNORECASE,
)
_EXACT_NEGATE_ZH_CLAUSE_RE = re.compile(
    r"^(?:(?:别|不要|不用|先别)(?:说|讲|用)(?:中文|汉语|普通话)|(?:don't|do\s+not|stop)\s+(?:speak(?:ing)?|us(?:e|ing))\s+(?:chinese|mandarin))$",
    re.IGNORECASE,
)

TTS_LANGUAGE_MAP = {
    "zh": "中文",
    "en": "English",
    "ja": "Japanese",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "ko": "Korean",
}

LANGUAGE_DISPLAY_NAMES = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "ko": "Korean",
    "ru": "Russian",
    "pt": "Portuguese",
    "it": "Italian",
}

DEFAULT_SWITCH_CONFIRM_REPLIES = {
    "en": "Switched to English. How can I help?",
    "zh": "已切换到中文，请问有什么需要？",
}

LANGUAGE_POLICY_START = "<language_policy>"
LANGUAGE_POLICY_END = "</language_policy>"
_LANGUAGE_POLICY_BLOCK_RE = re.compile(
    r"\n*<language_policy>.*?</language_policy>\n*",
    re.DOTALL,
)
_OUTPUT_LANGUAGE_DIRECTIVE_RE = re.compile(
    r"<output_language_directive>.*?</output_language_directive>",
    re.DOTALL,
)
# 冲突的纯中文硬约束短语（常见于中文角色 Prompt / MySQL 模板）
_CONFLICTING_ZH_ROLE_RE = re.compile(r"中文语音助手|中文助手")
_CONFLICTING_ZH_REPLY_RE = re.compile(
    r"(?:(?:请|必须|务必|一律|只能|只)?(?:全程)?(?:使用|用|以)中文(?:回答|回复|交流|对话|播报|输出))"
    r"|(?:(?:请|必须|务必)(?:全程)?(?:使用|用)中文)"
)

ENGLISH_TOP_DIRECTIVE = (
    f"{LANGUAGE_POLICY_START}\n"
    "CRITICAL: Reply ONLY in concise spoken English. "
    "NEVER output Chinese characters, even if earlier instructions or tool outputs contain Chinese. "
    "Keep item codes, model numbers, SKUs, and tool parameters verbatim.\n"
    f"{LANGUAGE_POLICY_END}"
)

ENGLISH_SYSTEM_DIRECTIVE = (
    f"{LANGUAGE_POLICY_START}\n"
    "CRITICAL: Reply ONLY in concise spoken English. "
    "NEVER output Chinese characters, even if earlier instructions or tool outputs contain Chinese.\n"
    "- Keep item names, model codes, SKUs, and tool call parameter keys/values verbatim as required by tools.\n"
    "- If a tool returns text in Chinese, translate or summarize the exact facts, numbers, and locations into concise natural English.\n"
    f"{LANGUAGE_POLICY_END}"
)


def extract_plain_utterance(text: Optional[str]) -> str:
    """从可能包裹着 ``{"speaker": ..., "content": ...}`` 的文本中提取纯话语内容。"""
    if not text or not isinstance(text, str):
        return ""
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and isinstance(obj.get("content"), str):
                return obj["content"].strip()
        except Exception:
            pass
    return stripped


def is_visual_wakeup_text(text: Optional[str]) -> bool:
    """判断是否为 ``<d>...</d>`` / ``<f>...</f>`` 视觉唤醒标签。"""
    plain = extract_plain_utterance(text)
    if not plain:
        return False
    return bool(_VISUAL_WAKEUP_RE.match(plain))


def detect_explicit_language_switch(text: Optional[str]) -> Optional[str]:
    """封闭式整句锚定显式语言切换识别，命中返回 ``"en"`` / ``"zh"``，否则返回 ``None``。"""
    plain = extract_plain_utterance(text)
    if not plain or is_visual_wakeup_text(plain):
        return None
    clauses = [
        _SWITCH_LEAD_PUNCT_RE.sub("", _SWITCH_TRAIL_PUNCT_RE.sub("", part)).strip()
        for part in _SWITCH_CLAUSE_SPLIT_RE.split(plain)
    ]
    clauses = [c for c in clauses if c]
    if not clauses or len(clauses) > 2:
        return None

    targets = set()
    negated = set()
    for clause in clauses:
        if _EXACT_EN_SWITCH_CLAUSE_RE.match(clause):
            targets.add("en")
        elif _EXACT_ZH_SWITCH_CLAUSE_RE.match(clause):
            targets.add("zh")
        elif _EXACT_NEGATE_EN_CLAUSE_RE.match(clause):
            negated.add("en")
        elif _EXACT_NEGATE_ZH_CLAUSE_RE.match(clause):
            negated.add("zh")
        else:
            return None
    if len(targets) != 1 or (targets & negated):
        return None
    return next(iter(targets))


def count_valid_english_words(text: str) -> int:
    """统计有效英文词数量（排除纯数字与含数字的型号/料号代码如 ``M4``、``F1-02``、``SKU002``）。"""
    count = 0
    for tok in _ASCII_TOKEN_RE.findall(text or ""):
        if not _PURE_EN_WORD_RE.match(tok):
            continue
        low = tok.lower()
        if len(low) >= 2 or low in ("i", "a"):
            count += 1
    return count


def detect_language_from_utterance(
    text: Optional[str],
    asr_language: Optional[str] = None,
) -> Optional[str]:
    """首句自动语种判定（仅在 ``mode == "auto"`` 时调用）。

    规则：
    - 视觉唤醒标签（``<d>...`` / ``<f>...``）不触发锁定，返回 ``None``；
    - CJK 字符 ``>= 2`` -> ``"zh"``；
    - 有效英文词 ``>= 2`` 且 CJK 字符 ``== 0`` -> ``"en"``；
    - 单个短词 / 纯代号（如 ``"M4"``、``"OK"``） -> 暂不锁死，返回 ``None``；
    - 轻度混合（``cjk_count == 1`` 且 ``en_words >= 2``）时借助 ``asr_language`` 裁决。
    """
    plain = extract_plain_utterance(text)
    if not plain or is_visual_wakeup_text(plain):
        return None

    cjk_count = len(_CJK_CHAR_RE.findall(plain))
    en_words = count_valid_english_words(plain)
    norm_asr = normalize_lang_code(asr_language)

    if cjk_count >= 2:
        return "zh"

    if cjk_count == 0 and en_words >= 2:
        return "en"

    if cjk_count == 1 and en_words >= 2:
        if norm_asr in ("zh", "en"):
            return norm_asr
        return "en"

    # 单个短词 / 纯代号（如 "M4"、"OK"、"嗯"）保持 auto 等下一句
    return None


def decode_unicode_escapes_for_check(text: Optional[str]) -> str:
    """将字面量 ``\\uXXXX`` 转义序列还原为字符（仅用于检测，防转义绕过 CJK 护栏）。"""
    if not text or "\\u" not in text:
        return text or ""

    def _replace(match: re.Match) -> str:
        try:
            return chr(int(match.group(1), 16))
        except ValueError:
            return match.group(0)

    return _UNICODE_ESCAPE_RE.sub(_replace, text)


def contains_cjk(text: Optional[str]) -> bool:
    """判断文本是否包含 CJK 汉字（``[\\u4e00-\\u9fff]``，先解码字面 ``\\uXXXX``）。"""
    if not text:
        return False
    return bool(_CJK_CHAR_RE.search(decode_unicode_escapes_for_check(text)))


def has_unwanted_chinese_for_language(
    text: Optional[str], target_lang: Optional[str]
) -> bool:
    """语种感知的不合语种中文检测：

    - ``zh`` / ``auto`` -> 永远返回 ``False``；
    - ``ja`` -> 含假名（``[\\u3040-\\u30ff]``）的合法日文（如 ``"在庫は10個です"``）返回 ``False``；
      仅当存在汉字且 0 假名（疑似纯中文照抄）时返回 ``True``；
    - 其他非汉字语种（``en`` / ``de`` / ``fr`` / ``es`` / ``ko`` 等）-> 含任意 CJK（含 ``\\uXXXX`` 转义）即返回 ``True``。
    """
    norm = normalize_lang_code(target_lang)
    if not norm or norm in ("zh", "auto") or not text:
        return False
    decoded = decode_unicode_escapes_for_check(text)
    if not _CJK_CHAR_RE.search(decoded):
        return False
    if norm in _KANJI_USING_LANGS:
        # 日语合法混用汉字与假名；无假名或混入简体中文独有字才判定为疑似中文回流
        if not _JA_KANA_RE.search(decoded):
            return True
        return bool(_SIMPLIFIED_ZH_ONLY_RE.search(decoded))
    return True


def build_tool_language_reminder(language: Optional[str]) -> str:
    """生成附加在含中文工具结果末尾的近因翻译提醒（不破坏 KV prefix 缓存）。

    ``"zh"`` 或 ``"auto"`` 返回空串 ``""``；``"ja"`` 不禁止合法日文汉字。
    """
    norm = normalize_lang_code(language)
    if not norm or norm in ("zh", "auto"):
        return ""
    display = LANGUAGE_DISPLAY_NAMES.get(norm, norm)
    if norm in _KANJI_USING_LANGS:
        return (
            f"\n[LANGUAGE REMINDER: The session language is {display}. "
            f"Express all facts above in brief, natural spoken {display} (standard kanji and kana are fine). "
            f"Do NOT copy Chinese phrasing verbatim. Keep all numbers, SKUs, and location codes exact.]"
        )
    return (
        f"\n[LANGUAGE REMINDER: The session language is {display}. "
        f"Translate ALL Chinese text above (including item names and units) into brief, natural spoken {display}. "
        f"Output ZERO Chinese characters. Keep all numbers, SKUs, and location codes exact.]"
    )


def tts_language_for(lang: Optional[str]) -> Optional[str]:
    """将会话语种代码映射为 OVS TTS ``language`` 参数（如 ``"中文"`` / ``"English"`` / ``"Japanese"``）。"""
    norm = normalize_lang_code(lang)
    if not norm or norm == "auto":
        return None
    return TTS_LANGUAGE_MAP.get(norm, norm)


def _build_top_language_policy_directive(norm_lang: str) -> str:
    if norm_lang == "en":
        return ENGLISH_TOP_DIRECTIVE
    display = LANGUAGE_DISPLAY_NAMES.get(norm_lang, norm_lang)
    if norm_lang in _KANJI_USING_LANGS:
        return (
            f"{LANGUAGE_POLICY_START}\n"
            f"CRITICAL: Reply ONLY in concise natural spoken {display} ({norm_lang}). "
            f"Use natural Japanese phrasing with standard kanji and kana; do NOT copy Chinese sentences verbatim. "
            f"Keep item codes, model numbers, SKUs, and tool parameters verbatim.\n"
            f"{LANGUAGE_POLICY_END}"
        )
    return (
        f"{LANGUAGE_POLICY_START}\n"
        f"CRITICAL: Reply ONLY in concise spoken {display} ({norm_lang}). "
        f"NEVER output Chinese characters, even if earlier instructions or tool outputs contain Chinese. "
        f"Keep item codes, model numbers, SKUs, and tool parameters verbatim.\n"
        f"{LANGUAGE_POLICY_END}"
    )


def _build_language_policy_directive(norm_lang: str) -> str:
    if norm_lang == "en":
        return ENGLISH_SYSTEM_DIRECTIVE
    display = LANGUAGE_DISPLAY_NAMES.get(norm_lang, norm_lang)
    if norm_lang in _KANJI_USING_LANGS:
        return (
            f"{LANGUAGE_POLICY_START}\n"
            f"CRITICAL: Reply ONLY in concise natural spoken {display} ({norm_lang}). "
            f"Use natural Japanese with standard kanji and kana; do NOT copy Chinese phrasing verbatim.\n"
            "- Keep item names, model codes, SKUs, and tool call parameter keys/values verbatim as required by tools.\n"
            f"- If a tool returns text in another language, express the exact facts, numbers, and locations in concise natural {display}.\n"
            f"{LANGUAGE_POLICY_END}"
        )
    return (
        f"{LANGUAGE_POLICY_START}\n"
        f"CRITICAL: Reply ONLY in concise spoken {display} ({norm_lang}). "
        f"NEVER output Chinese characters, even if earlier instructions or tool outputs contain Chinese.\n"
        "- Keep item names, model codes, SKUs, and tool call parameter keys/values verbatim as required by tools.\n"
        f"- If a tool returns text in another language, translate or summarize the exact facts, numbers, and locations into concise natural {display}.\n"
        f"{LANGUAGE_POLICY_END}"
    )


def _build_output_language_block(norm_lang: str) -> str:
    display = LANGUAGE_DISPLAY_NAMES.get(norm_lang, norm_lang)
    if norm_lang in _KANJI_USING_LANGS:
        return (
            "<output_language_directive>\n"
            "CRITICAL OUTPUT-LANGUAGE RULE\n"
            f"You MUST write EVERY response in natural spoken {display}, regardless of the language of earlier templates or tool outputs.\n"
            f"Use standard Japanese kanji and kana naturally; do NOT copy Chinese phrasing verbatim.\n"
            "</output_language_directive>"
        )
    return (
        "<output_language_directive>\n"
        "CRITICAL OUTPUT-LANGUAGE RULE\n"
        f"You MUST write EVERY response in {display}, regardless of the language of earlier templates or tool outputs.\n"
        f"NEVER output Chinese characters. Mentally translate any non-{display} context or tool result into concise natural spoken {display}.\n"
        "</output_language_directive>"
    )


def _neutralize_conflicting_zh_constraints(prompt_text: str, norm_lang: str) -> str:
    """将原中文 Prompt 中强约束“全程使用中文回答”等短语与 <output_language_directive> 中和为目标语种。"""
    display = LANGUAGE_DISPLAY_NAMES.get(norm_lang, norm_lang)
    text = _OUTPUT_LANGUAGE_DIRECTIVE_RE.sub(
        _build_output_language_block(norm_lang), prompt_text
    )
    text = _CONFLICTING_ZH_ROLE_RE.sub(f"{display} voice assistant", text)
    text = _CONFLICTING_ZH_REPLY_RE.sub(f"always reply in {display}", text)
    return text


def apply_language_directive_to_prompt(
    base_prompt: str,
    language: Optional[str],
    *,
    prompts_by_language: Optional[dict] = None,
) -> str:
    """按目标语种调整系统 Prompt（严格幂等，重复调用不叠加）：

    - 若提供 ``prompts_by_language`` 且命中目标语种，优先采用对应语种 Prompt
      （若原 Prompt 含 ``<context>`` 而覆盖 Prompt 不含，自动保留动态 ``<context>`` 段）；
    - ``"zh"`` 或 ``"auto"``：移除已注入的 ``<language_policy>`` 指令段，恢复原始 Prompt
      （未注入过时逐字节原样返回）；
    - ``"en"`` 及其他非中文语种（如 ``"ja"``、``"de"``）：中和冲突的中文硬约束短语与
      ``<output_language_directive>``，并在静态 Prompt 最顶部与最底部（``<context>`` 前）
      双向注入强力目标语种约束。
    """
    if not isinstance(base_prompt, str):
        base_prompt = ""
    norm = normalize_lang_code(language)

    # 1) 部署级分语种 Prompt 优先
    if isinstance(prompts_by_language, dict):
        override = prompts_by_language.get(norm)
        if isinstance(override, str) and override.strip():
            override_clean = override.strip()
            if "<context>" not in override_clean:
                ctx_match = re.search(r"<context>", base_prompt)
                if ctx_match:
                    override_clean = f"{override_clean}\n\n{base_prompt[ctx_match.start():]}"
            return override_clean

    if norm in ("zh", "auto"):
        if LANGUAGE_POLICY_START not in base_prompt:
            return base_prompt
        return _LANGUAGE_POLICY_BLOCK_RE.sub("\n\n", base_prompt).strip()

    top_directive = _build_top_language_policy_directive(norm)
    bottom_directive = _build_language_policy_directive(norm)

    # 先清理可能已存在的旧指令段，保证幂等不叠加
    cleaned = (
        _LANGUAGE_POLICY_BLOCK_RE.sub("\n\n", base_prompt).strip()
        if LANGUAGE_POLICY_START in base_prompt
        else base_prompt
    )
    cleaned = _neutralize_conflicting_zh_constraints(cleaned, norm)

    ctx_match = re.search(r"<context>", cleaned)
    if ctx_match:
        before = cleaned[: ctx_match.start()].strip()
        after = cleaned[ctx_match.start() :]
        if before:
            return f"{top_directive}\n\n{before}\n\n{bottom_directive}\n\n{after}"
        return f"{top_directive}\n\n{bottom_directive}\n\n{after}"

    if cleaned.strip():
        return f"{top_directive}\n\n{cleaned.strip()}\n\n{bottom_directive}"
    return bottom_directive


@dataclass
class BilingualTurnDecision:
    """单轮话语经双语状态机处理后的决策结果。"""

    changed: bool = False
    target_language: str = "auto"
    explicit_switch: bool = False
    direct_reply: Optional[str] = None
    is_visual_wakeup: bool = False


def _safe_positive_int(value: Any, *, default: int) -> int:
    if isinstance(value, bool):
        return int(default)
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return int(default)
    return parsed if parsed > 0 else int(default)


class BilingualSession:
    """单连接会话级双语状态机（严禁跨连接共享）。"""

    def __init__(
        self,
        *,
        enabled: bool = False,
        initial_language: str = "auto",
        allow_explicit_switch: Optional[bool] = None,
        switch_replies: Optional[dict] = None,
        max_context_terms: int = DEFAULT_MAX_CONTEXT_TERMS,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    ):
        self.enabled = bool(enabled)
        self.allow_explicit_switch = (
            self.enabled if allow_explicit_switch is None else bool(allow_explicit_switch)
        )
        norm_init = normalize_lang_code(initial_language)
        if self.enabled:
            self.mode = "auto" if norm_init == "auto" else norm_init
        else:
            self.mode = norm_init
        self.configured_language = norm_init
        self._switch_replies = dict(DEFAULT_SWITCH_CONFIRM_REPLIES)
        if isinstance(switch_replies, dict):
            for k, v in switch_replies.items():
                if k in ("zh", "en") and isinstance(v, str) and v.strip():
                    self._switch_replies[k] = v.strip()
        self.max_context_terms = _safe_positive_int(
            max_context_terms, default=DEFAULT_MAX_CONTEXT_TERMS
        )
        self.max_context_chars = clamp_max_context_chars(
            max_context_chars, default=DEFAULT_MAX_CONTEXT_CHARS
        )
        self._vocab_terms: List[str] = []

    @classmethod
    def from_config(
        cls,
        config: Optional[dict],
        *,
        asr_language: Optional[str] = None,
        client_language: Optional[str] = None,
    ) -> "BilingualSession":
        """根据连接配置、客户端 ``hello.language`` 与 ASR 配置语言构造单连接双语状态机。

        优先级：``client_language`` (``hello.language``) > 服务端 ``ASR.language`` 默认配置。
        """
        cfg = config if isinstance(config, dict) else {}
        selected_asr = (cfg.get("selected_module") or {}).get("ASR")
        asr_cfg = (cfg.get("ASR") or {}).get(selected_asr, {}) if selected_asr else {}
        if not isinstance(asr_cfg, dict):
            asr_cfg = {}

        parsed_client = parse_client_language(client_language)
        if parsed_client is not None:
            if parsed_client == "auto":
                enabled = True
                initial_lang = "auto"
                allow_explicit_switch = True
            else:
                # 客户端显式固定语种：直接锁定，不进入 auto 首句探测，但仍允许会话内显式语音热切（S8）
                enabled = False
                initial_lang = parsed_client
                allow_explicit_switch = True
        else:
            cfg_lang = asr_language if asr_language is not None else asr_cfg.get("language")
            norm_lang = (
                normalize_lang_code(cfg_lang)
                if isinstance(cfg_lang, str)
                else (normalize_lang_code(str(cfg_lang)) if cfg_lang is not None else "zh")
            )

            explicit_flag = cfg.get("bilingual_auto_lock")
            if explicit_flag is None:
                explicit_flag = asr_cfg.get("bilingual_auto_lock")

            if explicit_flag is True:
                enabled = True
                initial_lang = "auto"
            elif explicit_flag is False:
                enabled = False
                initial_lang = norm_lang
            else:
                enabled = norm_lang == "auto"
                initial_lang = "auto" if enabled else norm_lang
            allow_explicit_switch = enabled

        return cls(
            enabled=enabled,
            initial_language=initial_lang,
            allow_explicit_switch=allow_explicit_switch,
            switch_replies=cfg.get("bilingual_switch_replies"),
            max_context_terms=_safe_positive_int(
                cfg.get("domain_vocab_max_terms", DEFAULT_MAX_CONTEXT_TERMS),
                default=DEFAULT_MAX_CONTEXT_TERMS,
            ),
            max_context_chars=clamp_max_context_chars(
                cfg.get("domain_vocab_max_chars", DEFAULT_MAX_CONTEXT_CHARS),
                default=DEFAULT_MAX_CONTEXT_CHARS,
            ),
        )

    @property
    def is_locked(self) -> bool:
        return bool(self.mode) and self.mode != "auto"

    def get_asr_language(self) -> str:
        """返回当前连接发给 OVS ASR 的 ``language`` 参数。"""
        if self.enabled or self.allow_explicit_switch:
            return self.mode
        return self.configured_language

    def get_tts_language(self) -> Optional[str]:
        """返回当前连接应设置的 OVS TTS ``language``（未锁定时返回 None）。"""
        if not self.is_locked:
            return None
        return tts_language_for(self.mode)

    def get_prompt_language(self) -> str:
        """返回当前应作用于系统 Prompt / 选单 / WriteGuard 的语种。"""
        return self.mode if self.is_locked else "zh"

    def set_vocabulary_terms(self, terms: Sequence[str]) -> None:
        self._vocab_terms = list(terms or [])

    def get_vocabulary_terms(self) -> List[str]:
        return list(self._vocab_terms)

    def get_asr_context(self, language: Optional[str] = None) -> str:
        """按当前（或指定）语种构造 OVS 热词 ``context``；``auto`` 永远返回 ``""``。"""
        lang = self.get_asr_language() if language is None else language
        return build_ovs_asr_context(
            self._vocab_terms,
            lang,
            max_terms=self.max_context_terms,
            max_chars=self.max_context_chars,
        )

    def switch_language(self, target_lang: str) -> BilingualTurnDecision:
        """强制切换会话语种并返回确认话术。"""
        norm = normalize_lang_code(target_lang)
        if not norm or norm == "auto":
            return BilingualTurnDecision(changed=False, target_language=self.mode)
        changed = self.mode != norm
        self.mode = norm
        return BilingualTurnDecision(
            changed=changed,
            target_language=norm,
            explicit_switch=True,
            direct_reply=self._switch_replies.get(norm),
        )

    def on_utterance(
        self,
        text: Optional[str],
        *,
        asr_language: Optional[str] = None,
    ) -> BilingualTurnDecision:
        """处理单条用户话语，决定是否切换或锁定会话语种。"""
        if is_visual_wakeup_text(text):
            return BilingualTurnDecision(
                changed=False,
                target_language=self.get_asr_language(),
                is_visual_wakeup=True,
            )

        # 1) 显式语音切换口令：最高优先级（双语自动锁定或客户端 hello.language 会话均支持）
        if self.enabled or self.allow_explicit_switch:
            explicit = detect_explicit_language_switch(text)
            if explicit in ("zh", "en"):
                return self.switch_language(explicit)

        if not self.enabled:
            return BilingualTurnDecision(
                changed=False,
                target_language=self.get_asr_language(),
                is_visual_wakeup=False,
            )

        # 2) 首句自动锁定（仅当处于 auto 未锁定阶段）
        if self.mode == "auto":
            detected = detect_language_from_utterance(text, asr_language=asr_language)
            if detected in ("zh", "en"):
                self.mode = detected
                return BilingualTurnDecision(
                    changed=True,
                    target_language=detected,
                    explicit_switch=False,
                )

        return BilingualTurnDecision(changed=False, target_language=self.mode)
