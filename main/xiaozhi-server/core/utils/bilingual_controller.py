# -*- coding: utf-8 -*-
"""单连接双语会话、动态词表装载与多语种 Prompt 渲染控制器（BilingualController）。

封装自 ConnectionHandler 以控制 connection.py 体积，保持单连接严格隔离（绝不改共享 asr.language）。
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any, Optional, Tuple

from core.utils.bilingual_session import (
    BilingualSession,
    apply_language_directive_to_prompt,
    build_tool_language_reminder,
    has_unwanted_chinese_for_language,
    tts_language_for,
)
from core.utils.dialogue import Message
from core.utils.domain_vocab import (
    DEFAULT_MAX_CONTEXT_CHARS,
    DEFAULT_VOCAB_CACHE_TTL_SEC,
    build_ovs_asr_context,
    clamp_max_context_chars,
    get_cached_vocabulary,
    normalize_lang_code,
    parse_client_language,
    resolve_vocab_cache_binding,
)
from core.utils.util import get_system_error_response


class BilingualController:
    """挂接在 ConnectionHandler 上的双语会话联动控制器。"""

    def __init__(self, conn: Any, tag: str):
        self.conn = conn
        self.tag = tag

    def get_prompts_by_language(self) -> dict:
        cfg = getattr(self.conn, "config", None) or {}
        out = {}
        raw_map = cfg.get("prompts_by_language")
        if isinstance(raw_map, dict):
            for k, v in raw_map.items():
                if isinstance(v, str) and v.strip():
                    out[normalize_lang_code(k)] = v
        prompt_en = cfg.get("prompt_en")
        if isinstance(prompt_en, str) and prompt_en.strip() and "en" not in out:
            out["en"] = prompt_en
        return out

    def get_effective_session_language(self) -> Optional[str]:
        eff_lang = getattr(self.conn, "session_language", None)
        if not eff_lang:
            client_lang = getattr(self.conn, "client_language", None)
            if client_lang and client_lang != "auto":
                eff_lang = client_lang
        return eff_lang

    def get_active_non_zh_language(self) -> Optional[str]:
        active = getattr(self.conn, "session_language", None) or getattr(
            self.conn, "client_language", None
        )
        norm = normalize_lang_code(active) if active else "zh"
        return norm if norm and norm not in ("zh", "auto") else None

    def get_llm_error_reply(self) -> str:
        cfg = getattr(self.conn, "config", None) or {}
        if self.get_active_non_zh_language():
            return (
                cfg.get("llm_error_reply_en")
                or "Sorry, I'm a bit busy right now. Please try again in a moment."
            )
        return cfg.get("llm_error_reply") or get_system_error_response(cfg)

    def get_llm_context_overflow_reply(self) -> str:
        cfg = getattr(self.conn, "config", None) or {}
        if self.get_active_non_zh_language():
            return cfg.get(
                "llm_context_overflow_reply_en",
                "Too much context, let me clear it. Please say that again.",
            )
        return cfg.get("llm_context_overflow_reply", "信息太多，我先清一下，请再说一遍")

    def _get_prompt_lock(self) -> threading.RLock:
        lock = getattr(self.conn, "_prompt_lock", None)
        if lock is None:
            lock = threading.RLock()
            self.conn._prompt_lock = lock
        return lock

    def _bump_lang_revision(self) -> int:
        with self._get_prompt_lock():
            rev = getattr(self.conn, "_lang_revision", 0) + 1
            self.conn._lang_revision = rev
            return rev

    def get_raw_base_prompt_for_language(
        self, target_lang: Optional[str], fallback_prompt: Optional[str] = None
    ) -> Optional[str]:
        custom_role = getattr(self.conn, "_custom_role_prompt", None)
        if isinstance(custom_role, str) and custom_role.strip():
            return custom_role
        cfg = getattr(self.conn, "config", None) or {}
        norm = normalize_lang_code(target_lang) if target_lang else "zh"
        prompts_map = self.get_prompts_by_language()
        if norm and norm != "auto":
            lang_prompt = prompts_map.get(norm)
            if isinstance(lang_prompt, str) and lang_prompt.strip():
                return lang_prompt.strip()
        cfg_prompt = cfg.get("prompt")
        if isinstance(cfg_prompt, str) and cfg_prompt.strip():
            return cfg_prompt
        return fallback_prompt

    def render_prompt_with_manager(
        self,
        target_lang: Optional[str],
        fallback_prompt: Optional[str] = None,
        *,
        override_user_prompt: Optional[str] = None,
    ) -> Optional[str]:
        pm = getattr(self.conn, "prompt_manager", None)
        if pm is None or not getattr(pm, "base_prompt_template", None):
            return None
        user_prompt = (
            override_user_prompt
            if isinstance(override_user_prompt, str) and override_user_prompt.strip()
            else self.get_raw_base_prompt_for_language(
                target_lang, fallback_prompt=fallback_prompt
            )
        )
        if user_prompt is None:
            return None
        norm = normalize_lang_code(target_lang) if target_lang else None
        lang_override = norm if (norm and norm != "auto") else None
        return pm.build_enhanced_prompt(
            user_prompt,
            getattr(self.conn, "device_id", None),
            getattr(self.conn, "client_ip", None),
            emoji_enabled=(getattr(self.conn, "features", None) or {}).get("emoji", True),
            language_override=lang_override,
        )

    def change_system_prompt(
        self,
        prompt: str,
        *,
        already_rendered: bool = False,
        expected_lang_revision: Optional[int] = None,
    ) -> bool:
        if already_rendered:
            with self._get_prompt_lock():
                if (
                    expected_lang_revision is not None
                    and getattr(self.conn, "_lang_revision", 0) != expected_lang_revision
                ):
                    return False
                self.conn._base_system_prompt = prompt
                self.conn.prompt = prompt
                if getattr(self.conn, "dialogue", None) is not None:
                    self.conn.dialogue.update_system_message(prompt)
                return True

        with self._get_prompt_lock():
            self.conn._base_system_prompt = prompt
            self._bump_lang_revision()
            cfg = getattr(self.conn, "config", None) or {}
            cfg_prompt = (cfg.get("prompt") or "").strip() if isinstance(cfg.get("prompt"), str) else ""
            is_custom_role = bool(
                isinstance(prompt, str)
                and prompt.strip()
                and "<context>" not in prompt
                and prompt.strip() != cfg_prompt
            )
            if is_custom_role:
                self.conn._custom_role_prompt = prompt

            eff_lang = self.get_effective_session_language()
            norm_lang = normalize_lang_code(eff_lang) if eff_lang else None
            pm = getattr(self.conn, "prompt_manager", None)
            eff_prompt = None
            if (
                pm is not None
                and getattr(pm, "base_prompt_template", None)
                and norm_lang
                and norm_lang != "auto"
            ):
                if is_custom_role:
                    eff_prompt = self.render_prompt_with_manager(
                        eff_lang, override_user_prompt=prompt
                    )
                else:
                    fallback = (
                        cfg.get("prompt")
                        if isinstance(prompt, str) and "<context>" in prompt
                        else prompt
                    )
                    eff_prompt = self.render_prompt_with_manager(eff_lang, fallback_prompt=fallback)
            if eff_prompt is None:
                eff_prompt = apply_language_directive_to_prompt(
                    prompt,
                    eff_lang,
                    prompts_by_language=None if is_custom_role else self.get_prompts_by_language(),
                )
            self.conn.prompt = eff_prompt
            if getattr(self.conn, "dialogue", None) is not None:
                self.conn.dialogue.update_system_message(eff_prompt)
            return True

    def init_prompt_enhancement(self) -> None:
        conn = self.conn
        rev_before = getattr(conn, "_lang_revision", 0)
        conn.prompt_manager.update_context_info(conn, conn.client_ip)
        eff_lang = self.get_effective_session_language()
        raw_prompt = self.get_raw_base_prompt_for_language(
            eff_lang, fallback_prompt=conn.config.get("prompt", "")
        )
        norm_lang = normalize_lang_code(eff_lang) if eff_lang else None
        lang_override = norm_lang if (norm_lang and norm_lang != "auto") else None
        enhanced_prompt = conn.prompt_manager.build_enhanced_prompt(
            raw_prompt,
            conn.device_id,
            conn.client_ip,
            emoji_enabled=(conn.features or {}).get("emoji", True),
            language_override=lang_override,
        )
        if enhanced_prompt:
            applied = conn.change_system_prompt(
                enhanced_prompt,
                _already_rendered=True,
                _expected_lang_revision=rev_before,
            )
            if not applied:
                conn.logger.bind(tag=self.tag).debug("语种版本已变更，跳过过期的异步提示词增强覆盖")
                return
            conn.logger.bind(tag=self.tag).debug("系统提示词已增强更新")

    def get_bilingual_session(self) -> BilingualSession:
        sess = getattr(self.conn, "bilingual_session", None)
        if sess is None:
            cfg = getattr(self.conn, "config", None) or {}
            asr = getattr(self.conn, "asr", None)
            asr_lang = getattr(asr, "language", None) if asr is not None else None
            client_lang = getattr(self.conn, "client_language", None)
            sess = BilingualSession.from_config(
                cfg, asr_language=asr_lang, client_language=client_lang
            )
            existing_terms = getattr(self.conn, "_domain_vocab_terms", None) or []
            if existing_terms:
                sess.set_vocabulary_terms(existing_terms)
            self.conn.bilingual_session = sess
        return sess

    def hydrate_domain_vocab_from_cache(self) -> None:
        if getattr(self.conn, "_domain_vocab_terms", None):
            return
        cfg = getattr(self.conn, "config", None) or {}
        mcp_client = getattr(self.conn, "mcp_endpoint_client", None)
        endpoint_url = (
            (getattr(mcp_client, "endpoint_url", "") or "").strip()
            or (cfg.get("mcp_endpoint") or "").strip()
        )
        if not endpoint_url or endpoint_url == "null" or "你的" in endpoint_url:
            return
        binding = resolve_vocab_cache_binding(conn=self.conn, config=cfg)
        if binding is None:
            return
        cache_ns, cache_scope = binding
        try:
            ttl_sec = float(
                cfg.get("domain_vocab_cache_ttl_sec", DEFAULT_VOCAB_CACHE_TTL_SEC)
            )
        except (TypeError, ValueError):
            ttl_sec = DEFAULT_VOCAB_CACHE_TTL_SEC
        cached = get_cached_vocabulary(
            endpoint_url, scope_id=cache_scope, scope_namespace=cache_ns, ttl_sec=ttl_sec
        )
        if cached:
            self.conn._domain_vocab_terms = list(cached)
            sess = getattr(self.conn, "bilingual_session", None)
            if sess is not None:
                sess.set_vocabulary_terms(cached)

    def get_effective_asr_language(self) -> str:
        sess = self.get_bilingual_session()
        if sess.enabled or sess.allow_explicit_switch:
            return sess.get_asr_language()
        if getattr(self.conn, "session_language", None):
            return str(self.conn.session_language)
        return sess.get_asr_language()

    def get_effective_asr_context(self, language: Optional[str] = None) -> str:
        sess = self.get_bilingual_session()
        eff_lang = language if language is not None else self.get_effective_asr_language()
        if normalize_lang_code(eff_lang) == "auto":
            return ""
        terms = sess.get_vocabulary_terms() or list(
            getattr(self.conn, "_domain_vocab_terms", None) or []
        )
        if not terms:
            return ""
        max_chars = clamp_max_context_chars(
            getattr(sess, "max_context_chars", DEFAULT_MAX_CONTEXT_CHARS)
        )
        return build_ovs_asr_context(
            terms,
            eff_lang,
            max_terms=sess.max_context_terms,
            max_chars=max_chars,
        )

    def schedule_ovs_asr_config_update(self, language: str, context: str) -> None:
        asr = getattr(self.conn, "asr", None)
        updater = getattr(asr, "update_session_config", None) if asr is not None else None
        if not callable(updater):
            return
        loop = getattr(self.conn, "loop", None)
        if loop is None or loop.is_closed():
            return
        try:
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            if running_loop is loop:
                loop.create_task(updater(self.conn, language, context))
            else:
                asyncio.run_coroutine_threadsafe(
                    updater(self.conn, language, context), loop
                )
        except Exception as e:
            self.conn.logger.bind(tag=self.tag).debug(
                f"[Bilingual] 同步 OVS ASR config 失败: {e}"
            )

    def set_domain_vocabulary(self, terms) -> None:
        cleaned = list(terms or [])
        self.conn._domain_vocab_terms = cleaned
        sess = self.get_bilingual_session()
        sess.set_vocabulary_terms(cleaned)
        eff_lang = self.get_effective_asr_language()
        if normalize_lang_code(eff_lang) != "auto":
            ctx = self.get_effective_asr_context(eff_lang)
            self.schedule_ovs_asr_config_update(eff_lang, ctx)
            if ctx:
                self.conn.logger.bind(tag=self.tag).info(
                    f"[Bilingual] 动态词表已推送至 OVS ASR "
                    f"(lang={eff_lang!r}, asr_ctx_len={len(ctx)})"
                )

    def apply_bilingual_language(self, target_lang: str) -> None:
        norm = normalize_lang_code(target_lang)
        if not norm or norm == "auto":
            return
        with self._get_prompt_lock():
            self._bump_lang_revision()
            self.conn.session_language = norm

            ctx = self.get_effective_asr_context(norm)
            self.schedule_ovs_asr_config_update(norm, ctx)

            tts = getattr(self.conn, "tts", None)
            tts_lang = tts_language_for(norm)
            if tts is not None and tts_lang:
                if not hasattr(self.conn, "_initial_tts_language"):
                    self.conn._initial_tts_language = getattr(tts, "language", None)
                tts.language = tts_lang

            self.conn._get_write_guard().set_language(norm)

            custom_role = getattr(self.conn, "_custom_role_prompt", None)
            base_prompt = getattr(self.conn, "_base_system_prompt", None)
            if base_prompt is None:
                base_prompt = getattr(self.conn, "prompt", None)
                if base_prompt is None:
                    sys_msg = next(
                        (
                            m
                            for m in getattr(
                                getattr(self.conn, "dialogue", None), "dialogue", []
                            )
                            if getattr(m, "role", None) == "system"
                        ),
                        None,
                    )
                    base_prompt = sys_msg.content if sys_msg is not None else None
                if base_prompt is not None:
                    self.conn._base_system_prompt = base_prompt

            eff_prompt = self.render_prompt_with_manager(norm, fallback_prompt=base_prompt)
            if eff_prompt is None and base_prompt is not None:
                eff_prompt = apply_language_directive_to_prompt(
                    custom_role if isinstance(custom_role, str) and custom_role.strip() else base_prompt,
                    norm,
                    prompts_by_language=(
                        None
                        if isinstance(custom_role, str) and custom_role.strip()
                        else self.get_prompts_by_language()
                    ),
                )
            if eff_prompt is not None:
                self.conn.prompt = eff_prompt
                if getattr(self.conn, "dialogue", None) is not None:
                    self.conn.dialogue.update_system_message(eff_prompt)

            self.conn._inject_tool_call_fewshot()
        self.conn.logger.bind(tag=self.tag).info(
            f"[Bilingual] 会话语种已同步为 {norm!r} "
            f"(tts={tts_lang!r}, asr_ctx_len={len(ctx)})"
        )

    def apply_client_hello_language(self, raw_language) -> Optional[str]:
        lang = parse_client_language(raw_language)
        if lang is None:
            return None

        with self._get_prompt_lock():
            self._bump_lang_revision()
            self.conn.client_language = lang
            cfg = getattr(self.conn, "config", None) or {}
            asr = getattr(self.conn, "asr", None)
            asr_lang = getattr(asr, "language", None) if asr is not None else None
            cur = getattr(self.conn, "bilingual_session", None)
            terms = (
                cur.get_vocabulary_terms()
                if cur is not None
                else list(getattr(self.conn, "_domain_vocab_terms", None) or [])
            )
            sess = BilingualSession.from_config(
                cfg, asr_language=asr_lang, client_language=lang
            )
            if terms:
                sess.set_vocabulary_terms(terms)
            self.conn.bilingual_session = sess

            if lang == "auto":
                self.conn.session_language = None
                self.schedule_ovs_asr_config_update("auto", "")
                tts = getattr(self.conn, "tts", None)
                if tts is not None and hasattr(self.conn, "_initial_tts_language"):
                    tts.language = self.conn._initial_tts_language
                self.conn._get_write_guard().set_language("zh")
                custom_role = getattr(self.conn, "_custom_role_prompt", None)
                base_prompt = (
                    custom_role
                    if isinstance(custom_role, str) and custom_role.strip()
                    else (
                        getattr(self.conn, "_base_system_prompt", None)
                        or getattr(self.conn, "prompt", None)
                    )
                )
                rendered = self.render_prompt_with_manager("auto", fallback_prompt=base_prompt)
                if rendered is not None:
                    self.conn.prompt = rendered
                    if getattr(self.conn, "dialogue", None) is not None:
                        self.conn.dialogue.update_system_message(rendered)
                elif base_prompt is not None:
                    restored = apply_language_directive_to_prompt(
                        base_prompt,
                        "auto",
                        prompts_by_language=(
                            None
                            if isinstance(custom_role, str) and custom_role.strip()
                            else self.get_prompts_by_language()
                        ),
                    )
                    self.conn.prompt = restored
                    if getattr(self.conn, "dialogue", None) is not None:
                        self.conn.dialogue.update_system_message(restored)
                self.conn._inject_tool_call_fewshot()
            else:
                self.hydrate_domain_vocab_from_cache()
                self.apply_bilingual_language(lang)
        return lang

    def sync_session_language_to_components(self) -> None:
        lang = self.get_effective_session_language()
        if not lang or normalize_lang_code(lang) == "auto":
            return
        self.hydrate_domain_vocab_from_cache()
        self.apply_bilingual_language(lang)

    def _sync_write_guard_from_config(self) -> None:
        """独立于语言锁状态同步 WriteGuard 配置（支持在已锁定会话中新增或移除写工具覆盖规则）。"""
        cur_wg = getattr(self.conn, "_write_guard", None)
        cur_lang = (
            getattr(cur_wg, "language", None)
            or getattr(self.conn, "session_language", None)
            or "zh"
        )
        self.conn._write_guard = None
        self.conn._get_write_guard().set_language(cur_lang)

    def refresh_bilingual_session_from_config(self) -> None:
        self._sync_write_guard_from_config()
        cur = getattr(self.conn, "bilingual_session", None)
        if cur is not None and (cur.enabled or cur.allow_explicit_switch) and cur.is_locked:
            self.sync_session_language_to_components()
            return
        cfg = getattr(self.conn, "config", None) or {}
        asr = getattr(self.conn, "asr", None)
        asr_lang = getattr(asr, "language", None) if asr is not None else None
        client_lang = getattr(self.conn, "client_language", None)
        sess = BilingualSession.from_config(
            cfg, asr_language=asr_lang, client_language=client_lang
        )
        terms = (
            cur.get_vocabulary_terms()
            if cur is not None
            else list(getattr(self.conn, "_domain_vocab_terms", None) or [])
        )
        if terms:
            sess.set_vocabulary_terms(terms)
        self.conn.bilingual_session = sess
        if client_lang and client_lang != "auto":
            self.sync_session_language_to_components()
        elif normalize_lang_code(sess.get_asr_language()) != "auto":
            self.hydrate_domain_vocab_from_cache()

    def handle_bilingual_turn(
        self, query: str, current_sentence_id: str, turn_ctx: Any = None
    ) -> bool:
        if not query:
            return False
        if getattr(self.conn, "_skip_bilingual_lock_once", False):
            self.conn._skip_bilingual_lock_once = False
            return False

        sess = self.get_bilingual_session()
        if not sess.enabled and not sess.allow_explicit_switch:
            return False

        asr_lang = getattr(self.conn, "_last_asr_language", None)
        self.conn._last_asr_language = None
        decision = sess.on_utterance(query, asr_language=asr_lang)

        if decision.is_visual_wakeup:
            greeting = (getattr(self.conn, "config", None) or {}).get(
                "bilingual_wakeup_greeting"
            )
            if (
                sess.enabled
                and sess.mode == "auto"
                and isinstance(greeting, str)
                and greeting.strip()
            ):
                self.conn._speak_direct_and_record(
                    greeting.strip(), current_sentence_id, turn_ctx=turn_ctx
                )
                return True
            return False

        if decision.explicit_switch:
            self.apply_bilingual_language(decision.target_language)
            if turn_ctx is not None:
                turn_ctx.session_language = self.get_effective_session_language()
            if decision.direct_reply:
                self.conn._speak_direct_and_record(
                    decision.direct_reply, current_sentence_id, turn_ctx=turn_ctx
                )
                return True
            return False

        if decision.changed and decision.target_language and decision.target_language != "auto":
            self.apply_bilingual_language(decision.target_language)
            if turn_ctx is not None:
                turn_ctx.session_language = self.get_effective_session_language()
        return False

    def append_cjk_tool_language_reminder(
        self, content: str, *, turn_ctx: Any = None
    ) -> Tuple[str, bool]:
        """Layer 1：非中文会话下若 tool 消息含不合语种中文，在尾部追加近因翻译提醒（优先使用 turn_ctx 语种快照）。"""
        snap = getattr(turn_ctx, "session_language", None) if turn_ctx is not None else None
        if snap:
            norm = normalize_lang_code(snap)
            active_lang = norm if norm and norm not in ("zh", "auto") else None
        else:
            active_lang = self.get_active_non_zh_language()
        if active_lang is None or not has_unwanted_chinese_for_language(content, active_lang):
            return content, False
        reminder = build_tool_language_reminder(active_lang)
        if not reminder:
            return content, False
        return f"{content}{reminder}", True

    def inject_tool_call_fewshot(self) -> None:
        """幂等注入工具调用 few-shot 示例（支持随会话语种切换中/英文）。"""
        conn = self.conn
        if conn.intent_type != "function_call":
            return
        if getattr(conn, "func_handler", None) is None:
            return
        if getattr(conn, "dialogue", None) is None:
            return

        tools = conn.func_handler.get_functions() or []
        if not tools:
            return

        msgs = getattr(conn.dialogue, "dialogue", None) or []
        real_users = [
            m
            for m in msgs
            if getattr(m, "role", None) == "user" and not getattr(m, "is_temporary", False)
        ]
        real_other = [
            m
            for m in msgs
            if getattr(m, "role", None) not in ("system", "user")
            and not getattr(m, "is_temporary", False)
        ]

        active_lang = self.get_effective_session_language()
        norm_lang = normalize_lang_code(active_lang) if active_lang else "zh"
        target_fs_lang = "zh" if norm_lang in ("zh", "auto") else "en"

        prev_fs_lang = getattr(conn, "_fewshot_language", None)
        # 一旦已有 2 轮真实用户消息或已有真实助手/工具回复，停止修改 few-shot，避免破坏多轮顺序；
        # 仅在首句刚入栈且 auto->en 等语种切换导致 prev_fs_lang != target_fs_lang 时，允许在首条真实用户消息前原地替换。
        if real_other or len(real_users) > 1:
            return
        if len(real_users) == 1 and (prev_fs_lang is None or prev_fs_lang == target_fs_lang):
            return

        trailing_real_users: list = []
        if prev_fs_lang is not None and prev_fs_lang != target_fs_lang:
            system_msgs = [
                m for m in msgs if getattr(m, "role", None) == "system" and not getattr(m, "is_temporary", False)
            ]
            trailing_real_users = list(real_users)
            conn.dialogue.dialogue = list(system_msgs)
            msgs = conn.dialogue.dialogue

        existing_ids = {
            getattr(m, "tool_call_id", None)
            for m in msgs
            if getattr(m, "tool_call_id", None)
        }
        tool_names = {
            (t.get("function") or {}).get("name")
            for t in tools
            if isinstance(t, dict)
        }
        injected = 0
        is_en = target_fs_lang != "zh"

        da_tc_id = "fewshot_da_001"
        if da_tc_id not in existing_ids:
            if is_en:
                da_user = "Tell me a short story."
                da_args = '{"response": "Sure, what kind of story would you like? Adventure, sci-fi, or something funny?"}'
                da_tool_res = "Replied directly"
            else:
                da_user = "给我讲个故事吧"
                da_args = '{"response": "好呀，你想听什么类型的呀？童话、冒险还是搞笑的？选一个我给你开讲~"}'
                da_tool_res = "已直接回复"
            conn.dialogue.put(Message(role="user", content=da_user, is_temporary=True))
            conn.dialogue.put(Message(
                role="assistant",
                tool_calls=[{
                    "id": da_tc_id,
                    "function": {"arguments": da_args, "name": "direct_answer"},
                    "type": "function", "index": 0,
                }],
                is_temporary=True,
            ))
            conn.dialogue.put(Message(
                role="tool", tool_call_id=da_tc_id,
                content=da_tool_res, is_temporary=True,
            ))
            existing_ids.add(da_tc_id)
            injected += 1

        exit_tc_id = "fewshot_exit_001"
        if "handle_exit_intent" in tool_names and exit_tc_id not in existing_ids:
            if is_en:
                exit_user = "Goodbye"
                exit_args = '{"say_goodbye": "Goodbye, talk to you next time."}'
                exit_tool_res = "Exit intent handled"
                exit_assistant = "Goodbye, talk to you next time."
            else:
                exit_user = "拜拜"
                exit_args = '{"say_goodbye": "再见，下次再聊~"}'
                exit_tool_res = "退出意图已处理"
                exit_assistant = "再见，下次再聊~"
            conn.dialogue.put(Message(role="user", content=exit_user, is_temporary=True))
            conn.dialogue.put(Message(
                role="assistant",
                tool_calls=[{
                    "id": exit_tc_id,
                    "function": {"arguments": exit_args, "name": "handle_exit_intent"},
                    "type": "function", "index": 0,
                }],
                is_temporary=True,
            ))
            conn.dialogue.put(Message(
                role="tool", tool_call_id=exit_tc_id,
                content=exit_tool_res, is_temporary=True,
            ))
            conn.dialogue.put(Message(
                role="assistant", content=exit_assistant, is_temporary=True,
            ))
            existing_ids.add(exit_tc_id)
            injected += 1

        cfg = getattr(conn, "config", None) or {}
        if is_en and cfg.get("tool_call_fewshots_en") is not None:
            extra_fewshots = cfg.get("tool_call_fewshots_en") or []
        else:
            extra_fewshots = cfg.get("tool_call_fewshots") or []
        for idx, spec in enumerate(extra_fewshots):
            if not isinstance(spec, dict):
                continue
            spec_lang = spec.get("language")
            if spec_lang and normalize_lang_code(spec_lang) != target_fs_lang:
                continue
            tname = spec.get("tool_name")
            if not tname or tname not in tool_names:
                continue
            tc_id = str(spec.get("id") or f"fewshot_cfg_{idx:03d}")
            if tc_id in existing_ids:
                continue
            user_txt = spec.get("user")
            if not user_txt:
                continue
            raw_args = spec.get("arguments", {})
            args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
            raw_res = spec.get("tool_result", '{"ok": true}')
            res_str = raw_res if isinstance(raw_res, str) else json.dumps(raw_res, ensure_ascii=False)
            conn.dialogue.put(Message(role="user", content=user_txt, is_temporary=True))
            conn.dialogue.put(Message(
                role="assistant",
                tool_calls=[{
                    "id": tc_id,
                    "function": {"arguments": args_str, "name": tname},
                    "type": "function", "index": 0,
                }],
                is_temporary=True,
            ))
            conn.dialogue.put(Message(
                role="tool", tool_call_id=tc_id,
                content=res_str, is_temporary=True,
            ))
            if spec.get("assistant"):
                conn.dialogue.put(Message(
                    role="assistant", content=str(spec["assistant"]), is_temporary=True,
                ))
            existing_ids.add(tc_id)
            injected += 1

        for trailing_user in trailing_real_users:
            conn.dialogue.put(trailing_user)

        conn._fewshot_language = target_fs_lang
        if injected:
            conn.logger.bind(tag=self.tag).debug(
                f"已注入 {injected} 条工具调用 few-shot 示例 (lang={target_fs_lang})"
            )

    def cancel_llm_prefix_warmup(self) -> None:
        conn = self.conn
        task = getattr(conn, "_llm_prefix_warmup_task", None)
        if task is None or task.done():
            return
        loop = getattr(conn, "loop", None)
        if loop is not None and not loop.is_closed():
            try:
                if asyncio.get_running_loop() is loop:
                    task.cancel()
                    return
            except RuntimeError:
                pass
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass
        else:
            task.cancel()

    async def is_device_mcp_ready(self) -> bool:
        conn = self.conn
        if not (getattr(conn, "features", None) or {}).get("mcp"):
            return True
        mc = getattr(conn, "mcp_client", None)
        if mc is None:
            return False
        fn = getattr(mc, "is_ready", None)
        if callable(fn):
            res = fn()
            return bool(await res) if (asyncio.iscoroutine(res) or hasattr(res, "__await__")) else bool(res)
        return bool(getattr(mc, "ready", False))

    async def llm_prefix_warmup_later(self, delay: float, reason: str) -> None:
        conn = self.conn
        try:
            if (getattr(conn, "features", None) or {}).get("mcp") and not await self.is_device_mcp_ready():
                try:
                    wait_limit = max(
                        0.0,
                        float(conn.config.get("llm_prefix_warmup_wait_device_mcp_sec", 1.5)),
                    )
                except (TypeError, ValueError):
                    wait_limit = 1.5
                if wait_limit > 0:
                    deadline = time.monotonic() + wait_limit
                    while not await self.is_device_mcp_ready():
                        if conn.stop_event.is_set() or getattr(conn, "_llm_chat_active", 0) > 0:
                            return
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            break
                        await asyncio.sleep(min(0.05, rem))
            if delay > 0:
                await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        if conn.stop_event.is_set() or getattr(conn, "_llm_chat_active", 0) > 0:
            return
        try:
            await asyncio.to_thread(conn._warm_llm_prefix, reason)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            conn.logger.bind(tag=self.tag).warning(f"LLM prefix warmup ({reason}) 失败: {e}")
