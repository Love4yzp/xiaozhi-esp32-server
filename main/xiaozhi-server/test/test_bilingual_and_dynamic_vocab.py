# -*- coding: utf-8 -*-
"""Phase 2 无 GPU 单元测试：
1. 会话级中英双语自动锁定状态机（bilingual_session + ConnectionHandler + SelectionPrompts + WriteGuard）
2. 动态 MCP get_domain_vocabulary 隐藏、解析、TTL 缓存与按语种严格过滤
3. OVS ASR 客户端按 conn 隔离 language / X-OVS-ASR-Context、config 帧、config_ack、final.language 捕获
4. Matcha TTS 英文数字与常见工业规格/单位展开及 OVS TTS 集成（绝不触碰中文文本）
"""

import asyncio
import json
import os
import queue
import re
import struct
import sys
import threading
import uuid
from types import SimpleNamespace
from unittest.mock import patch


def _bootstrap():
    import importlib

    roots = []
    if "__file__" in globals():
        roots.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cwd = os.getcwd()
    roots += [cwd, os.path.join(cwd, "main", "xiaozhi-server")]
    for root in reversed(roots):
        if os.path.isdir(os.path.join(root, "core")) and root not in sys.path:
            sys.path.insert(0, root)
    for mod in ("av", "opuslib_next"):
        try:
            importlib.import_module(mod)
        except ImportError:
            sys.modules[mod] = SimpleNamespace()


_bootstrap()

from config.logger import setup_logging  # noqa: E402
from core.connection import ConnectionHandler  # noqa: E402
from core.handle.helloHandle import checkWakeupWords, handleHelloMessage  # noqa: E402
from core.providers.asr.openvoicestream import ASRProvider as OVSASRProvider  # noqa: E402
from core.providers.tools.base import ToolDefinition, ToolExecutor, ToolType  # noqa: E402
from core.providers.tools.mcp_endpoint.mcp_endpoint_client import (  # noqa: E402
    MCPEndpointClient,
)
from core.providers.tools.mcp_endpoint.mcp_endpoint_executor import (  # noqa: E402
    MCPEndpointExecutor,
)
from core.providers.tools.mcp_endpoint.mcp_endpoint_handler import (  # noqa: E402
    fetch_and_apply_domain_vocabulary,
)
from core.providers.tools.unified_tool_manager import ToolManager  # noqa: E402
from core.providers.tts.dto.dto import ContentType, SentenceType  # noqa: E402
import core.providers.tts.openvoicestream_tts as ovs_tts_mod  # noqa: E402
from core.utils.bilingual_session import (  # noqa: E402
    BilingualSession,
    apply_language_directive_to_prompt,
    detect_explicit_language_switch,
    detect_language_from_utterance,
    is_visual_wakeup_text,
)
from core.utils.dialogue import Dialogue, Message  # noqa: E402
from core.utils.domain_vocab import (  # noqa: E402
    build_ovs_asr_context,
    clear_vocab_cache,
    get_cached_vocabulary,
    parse_domain_vocabulary_result,
    set_cached_vocabulary,
)
from core.utils.tts_en_normalizer import (  # noqa: E402
    is_english_tts_language,
    normalize_english_tts_text,
)
from core.utils.ui_selector import format_selection_prompt, get_selection_prompts  # noqa: E402
from core.utils.write_guard import WriteGuard  # noqa: E402
from plugins_func.register import Action, ActionResponse  # noqa: E402


# ---------------------------------------------------------------------------
# 测试替身
# ---------------------------------------------------------------------------
class FakeTTS:
    def __init__(self, language=None):
        self.language = language
        self.tts_text_queue = queue.Queue()
        self.tts_audio_queue = queue.Queue()
        self.tts_audio_first_sentence = False
        self.stored = {}
        self.spoken_one_sentence = []

    def store_tts_text(self, sentence_id, text):
        self.stored[sentence_id] = text

    def tts_one_sentence(self, conn, content_type, content_detail=None, **kw):
        if content_detail:
            self.spoken_one_sentence.append(content_detail)


class FakeASR:
    def __init__(self, language="auto"):
        self.language = language
        self.config_updates = []

    async def update_session_config(self, conn, language, context=""):
        self.config_updates.append((conn, language, context))
        return True


class FakeLLM:
    def __init__(self, reply="OK"):
        self.reply = reply
        self.calls = []

    def response(self, session_id, messages, **kw):
        self.calls.append((messages, None))
        yield self.reply

    def response_with_functions(self, session_id, messages, functions=None, **kw):
        self.calls.append((messages, functions))
        yield (self.reply, None)


class FakeWS:
    def __init__(self, incoming=None):
        self.sent = []
        self._incoming = list(incoming or [])
        self.closed = False

    async def send(self, payload):
        self.sent.append(payload)

    async def recv(self):
        if self._incoming:
            return self._incoming.pop(0)
        import websockets

        raise websockets.ConnectionClosed(None, None)

    async def close(self):
        self.closed = True


def _make_conn(
    *,
    asr_language="auto",
    bilingual_auto_lock=None,
    prompt="你是智能助手。\n<context>\n当前时间：{{current_time}}\n</context>",
    llm_reply="收到。",
    extra_config=None,
):
    conn = ConnectionHandler.__new__(ConnectionHandler)
    cfg = {
        "selected_module": {"ASR": "OpenVoiceStream"},
        "ASR": {"OpenVoiceStream": {"language": asr_language}},
        "llm_history_turns": 10,
        "tool_call_filler": "正在查询。",
    }
    if bilingual_auto_lock is not None:
        cfg["bilingual_auto_lock"] = bilingual_auto_lock
    if extra_config:
        cfg.update(extra_config)

    conn.config = cfg
    conn.session_id = "sess-test-" + uuid.uuid4().hex[:6]
    conn.logger = setup_logging()
    conn.dialogue = Dialogue()
    conn.prompt = None
    conn._base_system_prompt = None
    conn.client_language = None
    conn.session_language = None
    conn._last_asr_language = None
    conn._domain_vocab_terms = []
    conn._skip_bilingual_lock_once = False
    conn.bilingual_session = BilingualSession.from_config(cfg)
    conn.websocket = FakeWS()
    conn.welcome_msg = {"type": "hello", "session_id": conn.session_id}
    conn.audio_format = "opus"
    conn.client_aec = False
    conn.ui_rpc_seq = 0
    conn._ui_rpc_seq = 0
    conn.tts = FakeTTS(language="中文")
    conn.asr = FakeASR(language=asr_language)
    conn.llm = FakeLLM(reply=llm_reply)
    conn.memory = None
    conn.intent_type = "nointent"
    conn.func_handler = None
    conn.features = {"emoji": False}
    conn.current_speaker = None
    conn.system_introduced_speakers = set()
    conn.client_abort = False
    conn.stop_event = threading.Event()
    conn.sentence_id = None
    conn.loop = None
    conn._pending_tool_answer = False
    conn._last_tool_result_text = None
    conn._pending_selection = None
    conn._recent_candidates = []
    conn._selection_lock = threading.Lock()
    conn._write_guard = WriteGuard()
    conn._hold_tts_for_write_guard = False
    conn._turn_write_intent = False
    conn._turn_write_tool_succeeded = False
    conn._turn_write_tool_failed = False
    conn._llm_prefix_last_md5 = None
    conn._llm_prefix_last_tools = None
    conn._llm_prefix_last_tool_names = None
    conn._llm_chat_active = 0
    conn.change_system_prompt(prompt)
    return conn


def _drain_spoken_texts(tts: FakeTTS):
    out = []
    while not tts.tts_text_queue.empty():
        msg = tts.tts_text_queue.get_nowait()
        if msg.content_type == ContentType.TEXT and msg.content_detail:
            out.append(msg.content_detail)
    return out


# ===========================================================================
# 1. 双语状态机单元测试
# ===========================================================================
def test_bilingual_auto_zero_hotwords_and_non_locking_inputs():
    sess = BilingualSession(enabled=True, initial_language="auto")
    sess.set_vocabulary_terms(["螺栓 M4x12", "Jetson Orin NX 16G", "伺服电机 400W"])

    # auto 未锁定阶段永远零热词
    assert sess.mode == "auto"
    assert sess.get_asr_language() == "auto"
    assert sess.get_asr_context() == ""

    # 视觉唤醒标签不触发锁定
    for tag in ("<d>1 person</d>", "<f>Alice</f>", "  <d>2 people detected</d>"):
        assert is_visual_wakeup_text(tag) is True
        dec = sess.on_utterance(tag, asr_language="en")
        assert dec.changed is False
        assert dec.is_visual_wakeup is True
        assert sess.mode == "auto"
        assert sess.get_asr_context() == ""

    # 单个短词 / 纯型号代号不误锁
    for short_tok in ("M4", "OK", "ok", "F1-02", "SKU002", "嗯"):
        dec = sess.on_utterance(short_tok, asr_language="en")
        assert dec.changed is False, f"{short_tok!r} 不应锁死语种"
        assert sess.mode == "auto"
        assert sess.get_asr_context() == ""


def test_bilingual_first_utterance_auto_lock_zh_and_en():
    # 中文首句 -> 锁 zh
    sess_zh = BilingualSession(enabled=True, initial_language="auto")
    sess_zh.set_vocabulary_terms(["螺栓 M4x12", "伺服电机 400W"])
    dec_zh = sess_zh.on_utterance("查一下库存", asr_language="zh")
    assert dec_zh.changed is True
    assert dec_zh.explicit_switch is False
    assert sess_zh.mode == "zh"
    assert "螺栓 M4x12" in sess_zh.get_asr_context()

    # 英文首句 -> 锁 en
    sess_en = BilingualSession(enabled=True, initial_language="auto")
    sess_en.set_vocabulary_terms(["螺栓 M4x12", "Jetson Orin NX 16G", "伺服电机 400W"])
    dec_en = sess_en.on_utterance("take out one M4", asr_language="en")
    assert dec_en.changed is True
    assert dec_en.explicit_switch is False
    assert sess_en.mode == "en"
    en_ctx = sess_en.get_asr_context()
    assert "M4x12" in en_ctx
    assert "Jetson Orin NX 16G" in en_ctx
    assert "400W" in en_ctx
    assert not re.search(r"[\u4e00-\u9fff]", en_ctx)


def test_bilingual_explicit_voice_switch_commands():
    en_cmds = [
        "speak english",
        "switch to english",
        "English please",
        "in english",
        "说英文",
        "讲英文",
        "切换英文",
        "切到英文",
        "用英文",
    ]
    zh_cmds = [
        "说中文",
        "讲中文",
        "切换中文",
        "切到中文",
        "用中文",
        "speak chinese",
        "switch to chinese",
        "chinese please",
    ]
    for cmd in en_cmds:
        assert detect_explicit_language_switch(cmd) == "en", f"应识别为切英文: {cmd!r}"
    for cmd in zh_cmds:
        assert detect_explicit_language_switch(cmd) == "zh", f"应识别为切中文: {cmd!r}"

    # 普通业务查询不误触发切换
    assert detect_explicit_language_switch("check stock for M4") is None
    assert detect_explicit_language_switch("查一下螺栓库存") is None

    # 锁定后仍可双向热切换
    sess = BilingualSession(enabled=True, initial_language="auto")
    sess.on_utterance("帮我查一下库存")
    assert sess.mode == "zh"

    d1 = sess.on_utterance("speak english")
    assert d1.explicit_switch is True
    assert d1.target_language == "en"
    assert d1.direct_reply == "Switched to English. How can I help?"
    assert sess.mode == "en"

    d2 = sess.on_utterance("切回中文，说中文")
    assert d2.explicit_switch is True
    assert d2.target_language == "zh"
    assert d2.direct_reply == "已切换到中文，请问有什么需要？"
    assert sess.mode == "zh"


def test_connection_bilingual_end_to_end_switch_prompt_tts_and_guards():
    async def _run():
        conn = _make_conn(asr_language="auto", llm_reply="Sure, checking.")
        conn.loop = asyncio.get_running_loop()
        conn.set_domain_vocabulary(["螺栓 M4x12", "Jetson Orin NX 16G", "伺服电机 400W"])

        # 初始 auto：绝不推热词，不调 OVS update_session_config
        assert conn.get_effective_asr_language() == "auto"
        assert conn.get_effective_asr_context() == ""
        assert conn.asr.config_updates == []

        # 视觉唤醒不锁语种
        conn.chat("<d>1 person</d>")
        assert conn.bilingual_session.mode == "auto"
        assert conn.session_language is None
        _drain_spoken_texts(conn.tts)

        # 显式切换英文：直接播报确认语，不浪费 LLM 调用
        llm_calls_before = len(conn.llm.calls)
        conn.chat("switch to english")
        await asyncio.sleep(0)
        assert len(conn.llm.calls) == llm_calls_before
        spoken = _drain_spoken_texts(conn.tts)
        assert spoken == ["Switched to English. How can I help?"]
        assert conn.session_language == "en"
        assert conn.tts.language == "English"
        assert "<language_policy>" in conn.prompt
        assert "English" in conn.prompt
        # OVS config 帧收到英文纯 ASCII 热词
        assert len(conn.asr.config_updates) == 1
        _, lang_sent, ctx_sent = conn.asr.config_updates[-1]
        assert lang_sent == "en"
        assert "M4x12" in ctx_sent
        assert not re.search(r"[\u4e00-\u9fff]", ctx_sent)
        # 共享 asr.language 未被原地修改
        assert conn.asr.language == "auto"

        # SelectionPrompts & WriteGuard 已切为英文版
        sel_prompts = conn._get_selection_prompts()
        assert sel_prompts.cancel_label == "Cancel"
        assert sel_prompts.cancelled_reply == "Okay, cancelled."
        prompt_en = format_selection_prompt(
            {"options": [{"label": "Bolt M4x12"}, {"label": "Bolt M4x16"}]},
            has_screen_ui=False,
            prompts=sel_prompts,
        )
        assert "There are 2 options" in prompt_en

        wg = conn._get_write_guard()
        assert wg.language == "en"
        assert "not executed" in wg.fallback_reply
        assert "could not be completed" in wg.failed_write_reply
        retry_msg = wg.build_retry_system_message(
            [{"function": {"name": "stock_out"}}], language=wg.language
        )
        assert "System guard" in retry_msg["content"]
        assert "stock_out" in retry_msg["content"]

        # 切回中文：恢复原始中文 Prompt、TTS 语言、SelectionPrompts、WriteGuard，并同步中文热词
        llm_calls_before = len(conn.llm.calls)
        conn.chat("用中文")
        await asyncio.sleep(0)
        assert len(conn.llm.calls) == llm_calls_before
        assert _drain_spoken_texts(conn.tts) == ["已切换到中文，请问有什么需要？"]
        assert conn.session_language == "zh"
        assert conn.tts.language == "中文"
        assert "<language_policy>" not in conn.prompt
        assert "你是智能助手。" in conn.prompt
        assert conn._get_selection_prompts().cancel_label == "取消"
        assert conn._get_write_guard().language == "zh"
        assert "系统没有执行" in conn._get_write_guard().fallback_reply
        _, lang_zh, ctx_zh = conn.asr.config_updates[-1]
        assert lang_zh == "zh"
        assert "螺栓 M4x12" in ctx_zh

    asyncio.run(_run())


def test_monolingual_fixed_config_remains_compatible_with_dynamic_vocab():
    async def _run():
        conn = _make_conn(asr_language="zh", llm_reply="好的")
        conn.loop = asyncio.get_running_loop()
        assert conn.bilingual_session.enabled is False
        assert conn.get_effective_asr_language() == "zh"

        # 固定单语下动态词表仍生效并推送给 OVS
        conn.set_domain_vocabulary(["螺栓 M4x12", "伺服电机 400W"])
        await asyncio.sleep(0)
        assert len(conn.asr.config_updates) == 1
        _, lang_sent, ctx_sent = conn.asr.config_updates[0]
        assert lang_sent == "zh"
        assert "螺栓 M4x12" in ctx_sent

        # 固定单语下不拦截切换口令，走原有流程
        conn.chat("speak english")
        assert len(conn.llm.calls) == 1
        assert conn.session_language is None

    asyncio.run(_run())


# ===========================================================================
# 2. 动态 MCP get_domain_vocabulary：隐藏工具 + 解析 + TTL 缓存 + 严格语种过滤
# ===========================================================================
def test_hidden_internal_tool_get_domain_vocabulary_not_exposed_to_llm():
    conn = _make_conn()
    mcp_client = MCPEndpointClient(conn, endpoint_url="ws://127.0.0.1:9999/mcp")

    async def _setup():
        await mcp_client.add_tool(
            {
                "name": "get_domain_vocabulary",
                "description": "Return domain hotwords",
                "inputSchema": {"type": "object", "properties": {}, "required": []},
            }
        )
        await mcp_client.add_tool(
            {
                "name": "query_stock",
                "description": "Query inventory stock",
                "inputSchema": {"type": "object", "properties": {}, "required": []},
            }
        )
        await mcp_client.set_ready(True)

    asyncio.run(_setup())
    conn.mcp_endpoint_client = mcp_client

    tm = ToolManager(conn)
    tm.register_executor(ToolType.MCP_ENDPOINT, MCPEndpointExecutor(conn))

    # 服务端内部仍可见 get_domain_vocabulary
    assert mcp_client.has_tool("get_domain_vocabulary") is True
    assert tm.has_tool("get_domain_vocabulary") is True

    # 暴露给 LLM 的函数描述列表必须隐藏 get_domain_vocabulary
    descs = tm.get_function_descriptions()
    exposed_names = [d["function"]["name"] for d in descs]
    assert "query_stock" in exposed_names
    assert "get_domain_vocabulary" not in exposed_names


def test_parse_domain_vocabulary_and_ttl_cache_and_language_filter():
    clear_vocab_cache()

    # 兼容三种返回形态
    assert parse_domain_vocabulary_result({"terms": ["螺栓 M4x12", "400W"]}) == [
        "螺栓 M4x12",
        "400W",
    ]
    assert parse_domain_vocabulary_result(
        json.dumps({"data": {"terms": ["Jetson Orin NX 16G", "螺栓 M4x12"]}})
    ) == ["Jetson Orin NX 16G", "螺栓 M4x12"]
    mcp_wrapped = {
        "content": [
            {
                "type": "text",
                "text": json.dumps(
                    {"data": {"terms": ["伺服电机 400W", "螺栓 M4x12", "六角螺母"]}},
                    ensure_ascii=False,
                ),
            }
        ]
    }
    terms = parse_domain_vocabulary_result(mcp_wrapped)
    assert terms == ["伺服电机 400W", "螺栓 M4x12", "六角螺母"]

    # 严格按语种过滤
    sample_terms = [
        "螺栓 M4x12",
        "Jetson Orin NX 16G",
        "伺服电机 400W",
        "六角螺母",
        "深沟球轴承 6204-2RS",
        "屏蔽控制电缆 4x0.75",
    ]
    assert build_ovs_asr_context(sample_terms, "auto") == ""
    zh_ctx = build_ovs_asr_context(sample_terms, "zh")
    assert "螺栓 M4x12" in zh_ctx
    assert "六角螺母" in zh_ctx
    assert len(zh_ctx) <= 600

    en_ctx = build_ovs_asr_context(sample_terms, "en")
    assert not re.search(r"[\u4e00-\u9fff]", en_ctx), f"英文热词严禁出现汉字: {en_ctx!r}"
    assert "M4x12" in en_ctx
    assert "Jetson Orin NX 16G" in en_ctx
    assert "400W" in en_ctx
    assert "6204-2RS" in en_ctx
    assert "4x0.75" in en_ctx

    # 上限裁剪（max_terms / max_chars）
    long_terms = [f"ITEM-{i:04d}-LONGNAME" for i in range(100)]
    capped = build_ovs_asr_context(long_terms, "zh", max_terms=60, max_chars=200)
    assert len(capped) <= 200

    # TTL 缓存命中与过期
    url = "ws://127.0.0.1:8765/mcp"
    set_cached_vocabulary(url, ["A", "B"], now=100.0)
    assert get_cached_vocabulary(url, ttl_sec=300.0, now=250.0) == ["A", "B"]
    assert get_cached_vocabulary(url, ttl_sec=300.0, now=401.0) is None

    # 异步拉取 + 第二次命中缓存不再调 MCP
    async def _test_fetch():
        clear_vocab_cache()
        conn1 = _make_conn(asr_language="zh")
        conn1.loop = asyncio.get_running_loop()
        client1 = MCPEndpointClient(conn1, endpoint_url=url)
        await client1.add_tool(
            {
                "name": "get_domain_vocabulary",
                "description": "vocab",
                "inputSchema": {"type": "object", "properties": {}, "required": []},
            }
        )
        await client1.set_ready(True)

        call_count = 0

        async def _fake_call(mcp_client, tool_name, args="{}", timeout=8):
            nonlocal call_count
            call_count += 1
            return json.dumps(
                {"data": {"terms": ["螺栓 M4x12", "Jetson Orin NX 16G"]}},
                ensure_ascii=False,
            )

        with patch(
            "core.providers.tools.mcp_endpoint.mcp_endpoint_handler.call_mcp_endpoint_tool",
            side_effect=_fake_call,
        ):
            res1 = await fetch_and_apply_domain_vocabulary(client1)
            assert res1 == ["螺栓 M4x12", "Jetson Orin NX 16G"]
            assert call_count == 1
            assert conn1._domain_vocab_terms == ["螺栓 M4x12", "Jetson Orin NX 16G"]

            # 第二个连接复用同一 endpoint URL：命中 TTL 缓存，不重复调 MCP
            conn2 = _make_conn(asr_language="auto")
            conn2.loop = asyncio.get_running_loop()
            client2 = MCPEndpointClient(conn2, endpoint_url=url)
            await client2.add_tool(
                {
                    "name": "get_domain_vocabulary",
                    "description": "vocab",
                    "inputSchema": {"type": "object", "properties": {}, "required": []},
                }
            )
            await client2.set_ready(True)
            res2 = await fetch_and_apply_domain_vocabulary(client2)
            assert res2 == ["螺栓 M4x12", "Jetson Orin NX 16G"]
            assert call_count == 1
            # conn2 处于 auto：只存词表，不发热词
            assert conn2.get_effective_asr_context() == ""
            assert conn2.asr.config_updates == []

    asyncio.run(_test_fetch())
    clear_vocab_cache()


# ===========================================================================
# 3. OVS ASR 客户端：并发隔离、URL/Header 构造、config 帧、config_ack、final.language
# ===========================================================================
def test_ovs_asr_per_conn_isolation_headers_config_and_final_language():
    with patch.object(OVSASRProvider, "_fetch_capabilities", return_value=None):
        asr = OVSASRProvider(
            {
                "ws_url": "ws://127.0.0.1:8621/asr/stream",
                "api_key": "secret-key",
                "language": "auto",
            },
            delete_audio_file=True,
        )

    terms = ["螺栓 M4x12", "Jetson Orin NX 16G", "伺服电机 400W"]
    conn_auto = _make_conn(asr_language="auto")
    conn_auto.set_domain_vocabulary(terms)

    conn_zh = _make_conn(asr_language="auto")
    conn_zh.set_domain_vocabulary(terms)
    conn_zh.bilingual_session.switch_language("zh")
    conn_zh.session_language = "zh"

    conn_en = _make_conn(asr_language="auto")
    conn_en.set_domain_vocabulary(terms)
    conn_en.bilingual_session.switch_language("en")
    conn_en.session_language = "en"

    # 按 conn 构造 URL & Headers，且共享 asr.language 保持 "auto" 不变
    url_auto = asr._build_ws_url(conn=conn_auto)
    hdr_auto = asr._build_ws_headers(conn=conn_auto)
    assert "language=auto" in url_auto
    assert "X-OVS-ASR-Context" not in hdr_auto
    assert hdr_auto["Authorization"] == "Bearer secret-key"

    url_zh = asr._build_ws_url(conn=conn_zh)
    hdr_zh = asr._build_ws_headers(conn=conn_zh)
    assert "language=zh" in url_zh
    assert "螺栓 M4x12" in hdr_zh["X-OVS-ASR-Context"]

    url_en = asr._build_ws_url(conn=conn_en)
    hdr_en = asr._build_ws_headers(conn=conn_en)
    assert "language=en" in url_en
    assert "M4x12" in hdr_en["X-OVS-ASR-Context"]
    assert "Jetson Orin NX 16G" in hdr_en["X-OVS-ASR-Context"]
    assert not re.search(r"[\u4e00-\u9fff]", hdr_en["X-OVS-ASR-Context"])

    assert asr.language == "auto"

    # update_session_config + config_ack + final.language 捕获
    async def _test_ws_frames():
        fake_ws = FakeWS(
            incoming=[
                json.dumps({"type": "config_ack", "language": "en", "ok": True}),
                json.dumps(
                    {
                        "type": "final",
                        "text": "check stock for M4",
                        "is_final": True,
                        "language": "en",
                    }
                ),
            ]
        )
        asr.asr_ws = fake_ws
        asr._conn = conn_en
        asr._stop_sent = True
        asr._final_event = asyncio.Event()
        asr.asr_failed_reason = None

        # 发送 config 帧（不改 asr.language）
        sent = await asr.update_session_config(conn_en, "en", "M4x12, 400W")
        assert sent is True
        assert asr.language == "auto"
        cfg_msg = json.loads(fake_ws.sent[0])
        assert cfg_msg == {"type": "config", "language": "en", "context": "M4x12, 400W"}

        # auto 强制空 context
        sent_auto = await asr.update_session_config(conn_en, "auto", "SHOULD_BE_STRIPPED")
        assert sent_auto is True
        cfg_auto = json.loads(fake_ws.sent[1])
        assert cfg_auto == {"type": "config", "language": "auto", "context": ""}

        # 接收循环处理 config_ack 与 final.language
        await asr._receive_loop(conn_en)
        assert asr.asr_failed_reason is None
        assert asr.text == "check stock for M4"
        assert conn_en._last_asr_language == "en"

        # 断开时 update_session_config 安全返回 False
        asr.asr_ws = None
        assert await asr.update_session_config(conn_en, "zh", "螺栓") is False

    asyncio.run(_test_ws_frames())


# ===========================================================================
# 4. Matcha TTS 英文数字与规格展开 + OVS TTS 集成
# ===========================================================================
def test_tts_en_normalizer_numbers_units_specs_and_chinese_passthrough():
    # 整数与小数
    assert normalize_english_tts_text("146") == "one hundred forty six"
    assert normalize_english_tts_text("0.75") == "zero point seven five"
    assert normalize_english_tts_text("378") == "three hundred seventy eight"

    # 工业/仓管单位
    assert normalize_english_tts_text("400W") == "four hundred watts"
    assert normalize_english_tts_text("24V") == "twenty four volts"
    assert normalize_english_tts_text("5A") == "five amps"
    assert normalize_english_tts_text("16G") == "sixteen gigabytes"
    assert normalize_english_tts_text("305m") == "three hundred five meters"

    # 规格与库位
    assert normalize_english_tts_text("M4x12") == "M four by twelve"
    assert normalize_english_tts_text("4x0.75") == "four by zero point seven five"
    assert normalize_english_tts_text("F1-02") == "F one dash zero two"

    # 完整英文句子：展开自然且无任何残留阿拉伯数字
    sentence = "There are 146 units of M4x12 bolts (400W, 24V, 5A) at bin F1-02."
    expanded = normalize_english_tts_text(sentence)
    assert "one hundred forty six" in expanded
    assert "M four by twelve" in expanded
    assert "four hundred watts" in expanded
    assert "twenty four volts" in expanded
    assert "five amps" in expanded
    assert "F one dash zero two" in expanded
    assert not re.search(r"\d", expanded), f"展开后不应残留阿拉伯数字: {expanded!r}"

    # 含任意 CJK 汉字的中文/中英混杂回复 100% 原样不动
    zh_samples = [
        "当前库存 146 件，在 F1-02 库位。",
        "M4x12 螺栓剩余 378 个，功率 400W，电压 24V。",
        "电缆 4x0.75 还有 305m。",
    ]
    for s in zh_samples:
        assert normalize_english_tts_text(s) == s

    # 语言标识判断
    assert is_english_tts_language("en") is True
    assert is_english_tts_language("English") is True
    assert is_english_tts_language("en-US") is True
    assert is_english_tts_language("中文") is False
    assert is_english_tts_language("zh") is False
    assert is_english_tts_language(None) is False


def test_ovs_tts_applies_english_normalizer_only_for_english_non_cjk():
    captured_payloads = []

    class _FakeResp:
        status = 200
        headers = {}
        closed = False
        connection = object()

        def __init__(self):
            # 4 字节 sample_rate (16000 LE) + 极短静音
            self._chunks = [struct.pack("<I", 16000), b""]
            self.content = self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def readany(self):
            return self._chunks.pop(0) if self._chunks else b""

        def at_eof(self):
            return not self._chunks

    class _FakeSession:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None, headers=None):
            captured_payloads.append(dict(json or {}))
            return _FakeResp()

    with patch.object(ovs_tts_mod.TTSProvider, "_fetch_capabilities", return_value=None):
        tts = ovs_tts_mod.TTSProvider(
            {"base_url": "http://127.0.0.1:8621", "language": "English"},
            delete_audio_file=True,
        )
    tts.conn = SimpleNamespace(
        client_abort=False, stop_event=threading.Event(), sentence_id="s1"
    )
    tts.current_sentence_id = "s1"

    async def _run():
        with patch.object(ovs_tts_mod.aiohttp, "ClientSession", _FakeSession):
            # 1) English + 纯英文 -> 展开数字与规格
            await tts.text_to_speak("Stock is 146 of M4x12 at F1-02.")
            assert captured_payloads[-1]["text"] == (
                "Stock is one hundred forty six of M four by twelve at F one dash zero two."
            )
            assert captured_payloads[-1]["language"] == "English"

            # 2) English + 含汉字 -> 原样不动
            await tts.text_to_speak("库存 146 件 M4x12")
            assert captured_payloads[-1]["text"] == "库存 146 件 M4x12"

            # 3) 中文模式 + 纯英文 -> 原样不动
            tts.language = "中文"
            await tts.text_to_speak("Stock is 146 of M4x12 at F1-02.")
            assert captured_payloads[-1]["text"] == "Stock is 146 of M4x12 at F1-02."

    asyncio.run(_run())
    # 字幕队列首条仍保留原始文本（未把数字展开写进屏幕字幕）
    first_item = tts.tts_audio_queue.get_nowait()
    assert first_item[0] == SentenceType.FIRST
    assert first_item[2] == "Stock is 146 of M4x12 at F1-02."


def test_first_english_turn_updates_prompt_before_llm_and_survives_prompt_refresh():
    async def _run():
        conn = _make_conn(
            asr_language="auto",
            llm_reply="There are 146 units in stock.",
            extra_config={"bilingual_wakeup_greeting": "你好，有什么可以帮您？Hello, how can I help?"},
        )
        conn.loop = asyncio.get_running_loop()
        conn.set_domain_vocabulary(["螺栓 M4x12", "伺服电机 400W"])

        # 视觉唤醒 + 配置化双语问候：不调 LLM，不锁语种
        conn.chat("<d>1 person</d>")
        assert len(conn.llm.calls) == 0
        assert conn.bilingual_session.mode == "auto"
        assert _drain_spoken_texts(conn.tts) == ["你好，有什么可以帮您？Hello, how can I help?"]

        # 首句英文提问：在调用 LLM 之前就已锁定 en 并注入英文 system 指令
        conn._last_asr_language = "en"
        conn.chat("check stock for M4")
        await asyncio.sleep(0)
        assert conn.bilingual_session.mode == "en"
        assert conn.session_language == "en"
        assert conn.tts.language == "English"
        assert len(conn.llm.calls) == 1
        sent_messages, _ = conn.llm.calls[0]
        assert "<language_policy>" in sent_messages[0]["content"]
        assert "English" in sent_messages[0]["content"]

        # 晚到的 prompt 刷新不会抹掉已锁定的英文指令；切回中文后完整恢复增强版中文 prompt
        enhanced_zh = "你是增强版仓库助手。\n<context>\n时间：{{current_time}}\n</context>"
        conn.change_system_prompt(enhanced_zh)
        assert "<language_policy>" in conn.prompt
        assert "你是增强版仓库助手。" in conn.prompt

        conn.chat("说中文")
        await asyncio.sleep(0)
        assert conn.prompt == enhanced_zh

    asyncio.run(_run())


def test_ovs_asr_start_session_passes_per_conn_url_and_headers():
    with patch.object(OVSASRProvider, "_fetch_capabilities", return_value=None):
        asr = OVSASRProvider(
            {
                "ws_url": "ws://127.0.0.1:8621/asr/stream",
                "api_key": "k1",
                "language": "auto",
            },
            delete_audio_file=True,
        )

    conn_en = _make_conn(asr_language="auto")
    conn_en.asr_audio = []
    conn_en.set_domain_vocabulary(["螺栓 M4x12", "Jetson Orin NX 16G"])
    conn_en.bilingual_session.switch_language("en")
    conn_en.session_language = "en"

    connect_calls = []

    async def _fake_connect(url, **kwargs):
        connect_calls.append((url, kwargs.get("additional_headers")))
        return FakeWS()

    async def _run():
        with patch("core.providers.asr.openvoicestream.websockets.connect", side_effect=_fake_connect):
            await asr._start_session(conn_en)
            await asr._cleanup()

    asyncio.run(_run())
    assert len(connect_calls) == 1
    url, headers = connect_calls[0]
    assert "language=en" in url
    assert "X-OVS-ASR-Context" in headers
    assert "M4x12" in headers["X-OVS-ASR-Context"]
    assert not re.search(r"[\u4e00-\u9fff]", headers["X-OVS-ASR-Context"])
    assert asr.language == "auto"


def test_write_guard_english_false_claims_and_negations():
    assert WriteGuard.is_false_write_claim("I have stocked out 10 M4 bolts.") is True
    assert WriteGuard.is_false_write_claim("The order has been successfully recorded.") is True
    assert WriteGuard.is_false_write_claim("Sorry, that action was not executed.") is False
    assert WriteGuard.is_false_write_claim("Which item would you like to stock out?") is False


# ===========================================================================
# 5. 客户端 hello.language 协议规格测试（S1–S10）
# ===========================================================================
def _make_mock_ovs_tts(language="中文", captured_payloads=None):
    payloads = captured_payloads if captured_payloads is not None else []

    class _FakeResp:
        status = 200
        headers = {}
        closed = False
        connection = object()

        def __init__(self):
            self._chunks = [struct.pack("<I", 16000), b""]
            self.content = self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def readany(self):
            return self._chunks.pop(0) if self._chunks else b""

        def at_eof(self):
            return not self._chunks

    class _FakeSession:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None, headers=None):
            payloads.append(dict(json or {}))
            return _FakeResp()

    with patch.object(ovs_tts_mod.TTSProvider, "_fetch_capabilities", return_value=None):
        tts = ovs_tts_mod.TTSProvider(
            {"base_url": "http://127.0.0.1:8621", "language": language},
            delete_audio_file=True,
        )
    return tts, _FakeSession, payloads


def test_s1_hello_language_en_overrides_server_zh_default():
    """S1: hello.language='en' 覆盖服务端中文默认配置，且不污染共享 asr.language。"""
    with patch.object(OVSASRProvider, "_fetch_capabilities", return_value=None):
        shared_asr = OVSASRProvider(
            {"ws_url": "ws://127.0.0.1:8621/asr/stream", "language": "zh"},
            delete_audio_file=True,
        )

    async def _run():
        conn = _make_conn(asr_language="zh")
        conn.loop = asyncio.get_running_loop()
        conn.asr = shared_asr
        conn.set_domain_vocabulary(["螺母 M4", "螺栓 M4x12", "六角螺母", "Jetson Orin NX 16G"])

        await handleHelloMessage(
            conn,
            {"type": "hello", "version": 1, "language": "en", "transport": "websocket"},
        )

        assert conn.client_language == "en"
        assert conn.get_effective_asr_language() == "en"
        assert conn.bilingual_session.enabled is False  # 不进入 auto 首句探测
        assert conn.tts.language == "English"
        assert "<language_policy>" in conn.prompt
        assert "English" in conn.prompt
        assert conn._get_selection_prompts().cancel_label == "Cancel"
        assert conn._get_write_guard().language == "en"
        assert "not executed" in conn._get_write_guard().fallback_reply

        headers = shared_asr._build_ws_headers(conn=conn)
        url = shared_asr._build_ws_url(conn=conn)
        assert "language=en" in url
        ctx = headers["X-OVS-ASR-Context"]
        assert "M4" in ctx and "M4x12" in ctx and "Jetson Orin NX 16G" in ctx
        assert not re.search(r"[\u4e00-\u9fff]", ctx)
        assert shared_asr.language == "zh"

    asyncio.run(_run())


def test_s2_hello_language_zh_overrides_server_auto_and_en():
    """S2: hello.language='zh' 覆盖服务端 auto 或 en 配置，直接锁死 zh 并注入中文词表。"""
    async def _run():
        for server_lang in ("auto", "en"):
            with patch.object(OVSASRProvider, "_fetch_capabilities", return_value=None):
                shared_asr = OVSASRProvider(
                    {"ws_url": "ws://127.0.0.1:8621/asr/stream", "language": server_lang},
                    delete_audio_file=True,
                )
            conn = _make_conn(asr_language=server_lang)
            conn.loop = asyncio.get_running_loop()
            conn.asr = shared_asr
            conn.tts.language = "English"
            conn.set_domain_vocabulary(["螺栓 M4x12", "六角螺母"])

            await handleHelloMessage(conn, {"type": "hello", "language": "zh"})

            assert conn.client_language == "zh"
            assert conn.get_effective_asr_language() == "zh"
            assert conn.bilingual_session.enabled is False
            assert conn.tts.language == "中文"
            assert "<language_policy>" not in conn.prompt
            assert "你是智能助手。" in conn.prompt
            ctx = shared_asr._build_ws_headers(conn=conn)["X-OVS-ASR-Context"]
            assert "螺栓 M4x12" in ctx and "六角螺母" in ctx
            assert shared_asr.language == server_lang

    asyncio.run(_run())


def test_s3_hello_language_auto_overrides_server_fixed_zh():
    """S3: hello.language='auto' 覆盖服务端固定 zh，首句零热词，首句英文自动锁 en 并推 OVS config。"""
    async def _run():
        conn = _make_conn(asr_language="zh", llm_reply="Stock checked.")
        conn.loop = asyncio.get_running_loop()
        conn.set_domain_vocabulary(["螺母 M4", "螺栓 M4x12", "六角螺母"])

        await handleHelloMessage(conn, {"type": "hello", "language": "auto"})
        await asyncio.sleep(0)

        assert conn.client_language == "auto"
        assert conn.bilingual_session.enabled is True
        assert conn.bilingual_session.mode == "auto"
        assert conn.get_effective_asr_language() == "auto"
        assert conn.get_effective_asr_context() == ""

        # 验证 OVS ASR 握手不带任何热词头
        with patch.object(OVSASRProvider, "_fetch_capabilities", return_value=None):
            ovs_asr = OVSASRProvider(
                {"ws_url": "ws://127.0.0.1:8621/asr/stream", "language": "zh"},
                delete_audio_file=True,
            )
        assert "language=auto" in ovs_asr._build_ws_url(conn=conn)
        assert "X-OVS-ASR-Context" not in ovs_asr._build_ws_headers(conn=conn)

        # 首句英文触发自动锁定 en 并推送 OVS config 更新
        conn.asr.config_updates.clear()
        conn.chat("Check M4 nut stock")
        await asyncio.sleep(0)

        assert conn.bilingual_session.mode == "en"
        assert conn.session_language == "en"
        assert conn.tts.language == "English"
        assert "<language_policy>" in conn.prompt
        assert len(conn.asr.config_updates) == 1
        _, lang_sent, ctx_sent = conn.asr.config_updates[-1]
        assert lang_sent == "en"
        assert "M4" in ctx_sent
        assert not re.search(r"[\u4e00-\u9fff]", ctx_sent)

    asyncio.run(_run())


def test_s4_hello_language_normalization_and_multilingual_extension():
    """S4: zh-CN/en-US/EN/ja/de-DE 规范化与多语种透传（不误判 auto、不泄漏中文热词）。"""
    async def _run():
        with patch.object(OVSASRProvider, "_fetch_capabilities", return_value=None):
            shared_asr = OVSASRProvider(
                {"ws_url": "ws://127.0.0.1:8621/asr/stream", "language": "zh"},
                delete_audio_file=True,
            )

        cases = [
            ("zh-CN", "zh", True),
            ("en-US", "en", False),
            ("EN", "en", False),
            ("ja", "ja", False),
            ("de-DE", "de", False),
        ]
        for raw, expected, allow_cjk in cases:
            conn = _make_conn(asr_language="zh")
            conn.loop = asyncio.get_running_loop()
            conn.asr = shared_asr
            conn.set_domain_vocabulary(["螺栓 M4x12", "六角螺母", "伺服电机 400W"])

            await handleHelloMessage(conn, {"type": "hello", "language": raw})

            assert conn.client_language == expected
            assert conn.get_effective_asr_language() == expected
            assert conn.get_effective_asr_language() != "auto"
            url = shared_asr._build_ws_url(conn=conn)
            assert f"language={expected}" in url
            ctx = shared_asr._build_ws_headers(conn=conn)["X-OVS-ASR-Context"]
            if allow_cjk:
                assert "螺栓 M4x12" in ctx
                assert "<language_policy>" not in conn.prompt
            else:
                assert not re.search(r"[\u4e00-\u9fff]", ctx), f"{raw} 不应泄漏中文热词: {ctx!r}"
                assert "M4x12" in ctx and "400W" in ctx
                assert "<language_policy>" in conn.prompt
                if expected == "ja":
                    assert "Japanese" in conn.prompt
                elif expected == "de":
                    assert "German" in conn.prompt
        assert shared_asr.language == "zh"

    asyncio.run(_run())


def test_s5_hello_language_backward_compat_and_malformed_inputs():
    """S5: 缺失/空串/None/非字符串/畸形 language 静默忽略并回退服务端默认，照常回 welcome_msg。"""
    async def _run():
        payloads = [
            {"type": "hello", "version": 1},
            {"type": "hello", "language": ""},
            {"type": "hello", "language": "   "},
            {"type": "hello", "language": None},
            {"type": "hello", "language": 123},
            {"type": "hello", "language": ["zh"]},
            {"type": "hello", "language": {"code": "en"}},
            {"type": "hello", "language": "zh;drop table"},
        ]
        for msg in payloads:
            conn = _make_conn(asr_language="zh")
            conn.loop = asyncio.get_running_loop()
            await handleHelloMessage(conn, msg)

            assert conn.client_language is None
            assert conn.session_language is None
            assert conn.get_effective_asr_language() == "zh"
            assert len(conn.websocket.sent) == 1
            welcome = json.loads(conn.websocket.sent[0])
            assert welcome["type"] == "hello"

    asyncio.run(_run())


def test_s6_concurrent_connections_isolation_with_shared_asr_singleton():
    """S6: 共享 asr 单例并发接入 zh 与 en 连接，ASR/热词/TTS/Matcha 展开完全隔离。"""
    with patch.object(OVSASRProvider, "_fetch_capabilities", return_value=None):
        shared_asr = OVSASRProvider(
            {"ws_url": "ws://127.0.0.1:8621/asr/stream", "language": "zh"},
            delete_audio_file=True,
        )

    async def _run():
        terms = ["螺栓 M4x12", "六角螺母", "伺服电机 400W"]
        conn_a = _make_conn(asr_language="zh")
        conn_b = _make_conn(asr_language="zh")
        loop = asyncio.get_running_loop()
        conn_a.loop = loop
        conn_b.loop = loop
        conn_a.asr = shared_asr
        conn_b.asr = shared_asr

        tts_a, sess_a, payloads_a = _make_mock_ovs_tts(language="中文")
        tts_b, sess_b, payloads_b = _make_mock_ovs_tts(language="中文")
        tts_a.conn = conn_a
        tts_b.conn = conn_b
        tts_a.current_sentence_id = "sa"
        tts_b.current_sentence_id = "sb"
        conn_a.sentence_id = "sa"
        conn_b.sentence_id = "sb"
        conn_a.tts = tts_a
        conn_b.tts = tts_b

        conn_a.set_domain_vocabulary(terms)
        conn_b.set_domain_vocabulary(terms)

        await handleHelloMessage(conn_a, {"type": "hello", "language": "zh"})
        await handleHelloMessage(conn_b, {"type": "hello", "language": "en"})

        # ASR URL 与热词严格隔离
        assert "language=zh" in shared_asr._build_ws_url(conn=conn_a)
        assert "language=en" in shared_asr._build_ws_url(conn=conn_b)
        ctx_a = shared_asr._build_ws_headers(conn=conn_a)["X-OVS-ASR-Context"]
        ctx_b = shared_asr._build_ws_headers(conn=conn_b)["X-OVS-ASR-Context"]
        assert "螺栓 M4x12" in ctx_a and "六角螺母" in ctx_a
        assert "M4x12" in ctx_b and "400W" in ctx_b
        assert not re.search(r"[\u4e00-\u9fff]", ctx_b)

        # TTS 语言与 Matcha 英文展开严格隔离
        assert conn_a.tts.language == "中文"
        assert conn_b.tts.language == "English"
        with patch.object(ovs_tts_mod.aiohttp, "ClientSession", sess_a):
            await conn_a.tts.text_to_speak("当前库存 146 件，在 F1-02。")
        with patch.object(ovs_tts_mod.aiohttp, "ClientSession", sess_b):
            await conn_b.tts.text_to_speak("Stock is 146 packs at F1-02.")

        assert payloads_a[-1]["text"] == "当前库存 146 件，在 F1-02。"
        assert payloads_b[-1]["text"] == (
            "Stock is one hundred forty six packs at F one dash zero two."
        )
        # 共享 asr.language 始终保持 "zh"
        assert shared_asr.language == "zh"

    asyncio.run(_run())


def test_s7_async_init_race_safety_hello_before_components_ready():
    """S7: handleHelloMessage 早于 tts/dialogue/prompt/asr/mcp_endpoint 就绪，组件后到仍完整生效。"""
    async def _run():
        clear_vocab_cache()
        conn = _make_conn(asr_language="zh")
        conn.loop = asyncio.get_running_loop()
        # 模拟刚建立 WS 时组件尚未完成异步初始化
        conn.tts = None
        conn.dialogue = None
        conn.prompt = None
        conn._base_system_prompt = None
        conn.asr = None

        # 1) 先收到客户端 hello.language="en"
        await handleHelloMessage(conn, {"type": "hello", "language": "en"})
        assert conn.client_language == "en"
        assert conn.session_language == "en"

        # 2) 随后 TTS 就绪并同步
        conn.tts = FakeTTS(language="中文")
        conn._sync_session_language_to_components()
        assert conn.tts.language == "English"

        # 3) 随后 Dialogue 与中文 Prompt 就绪
        conn.dialogue = Dialogue()
        conn.change_system_prompt("你是仓库语音助手。\n<context>\n时间：{{current_time}}\n</context>")
        assert "<language_policy>" in conn.prompt
        assert "English" in conn.prompt
        assert conn.dialogue.dialogue[0].content == conn.prompt

        # 4) 随后 ASR 就绪并刷新配置
        conn.asr = FakeASR(language="zh")
        conn._refresh_bilingual_session_from_config()
        assert conn.get_effective_asr_language() == "en"

        # 5) 最后 MCP endpoint 连接并拉取 get_domain_vocabulary
        mcp_client = MCPEndpointClient(conn, endpoint_url="ws://127.0.0.1:9707/mcp")
        await mcp_client.add_tool(
            {
                "name": "get_domain_vocabulary",
                "description": "vocab",
                "inputSchema": {"type": "object", "properties": {}, "required": []},
            }
        )
        await mcp_client.set_ready(True)

        async def _fake_call(client, name, args="{}", timeout=8):
            return json.dumps(
                {"terms": ["螺栓 M4x12", "六角螺母", "伺服电机 400W"]},
                ensure_ascii=False,
            )

        with patch(
            "core.providers.tools.mcp_endpoint.mcp_endpoint_handler.call_mcp_endpoint_tool",
            side_effect=_fake_call,
        ):
            await fetch_and_apply_domain_vocabulary(mcp_client)
        await asyncio.sleep(0)

        assert conn.tts.language == "English"
        assert "<language_policy>" in conn.prompt
        assert len(conn.asr.config_updates) >= 1
        _, lang_sent, ctx_sent = conn.asr.config_updates[-1]
        assert lang_sent == "en"
        assert "M4x12" in ctx_sent and "400W" in ctx_sent
        assert not re.search(r"[\u4e00-\u9fff]", ctx_sent)
        clear_vocab_cache()

    asyncio.run(_run())


def test_s8_fixed_hello_language_still_supports_explicit_voice_switch():
    """S8: hello.language='zh' 固定语种后，仍支持口令 'Speak English' / '说中文' 0-LLM 双向热切。"""
    async def _run():
        conn = _make_conn(asr_language="zh")
        conn.loop = asyncio.get_running_loop()
        conn.set_domain_vocabulary(["螺栓 M4x12", "六角螺母"])

        await handleHelloMessage(conn, {"type": "hello", "language": "zh"})
        await asyncio.sleep(0)
        assert conn.get_effective_asr_language() == "zh"
        assert conn.tts.language == "中文"

        # 口令切英文（0 LLM）
        conn.chat("Speak English")
        await asyncio.sleep(0)
        assert len(conn.llm.calls) == 0
        assert _drain_spoken_texts(conn.tts) == ["Switched to English. How can I help?"]
        assert conn.session_language == "en"
        assert conn.get_effective_asr_language() == "en"
        assert conn.tts.language == "English"
        assert "<language_policy>" in conn.prompt
        _, lang_en, ctx_en = conn.asr.config_updates[-1]
        assert lang_en == "en"
        assert "M4x12" in ctx_en and not re.search(r"[\u4e00-\u9fff]", ctx_en)

        # 口令切回中文（0 LLM）
        conn.chat("说中文")
        await asyncio.sleep(0)
        assert len(conn.llm.calls) == 0
        assert _drain_spoken_texts(conn.tts) == ["已切换到中文，请问有什么需要？"]
        assert conn.session_language == "zh"
        assert conn.get_effective_asr_language() == "zh"
        assert conn.tts.language == "中文"
        assert "<language_policy>" not in conn.prompt
        _, lang_zh, ctx_zh = conn.asr.config_updates[-1]
        assert lang_zh == "zh"
        assert "螺栓 M4x12" in ctx_zh

    asyncio.run(_run())


def test_s9_hello_en_end_to_end_ui_selector_and_matcha_tts_normalizer():
    """S9: hello.language='en' 端到端选单（英文标题+Cancel+英文语音提示）+ Matcha 数字/库位展开（字幕留原文）。"""
    async def _run():
        conn = _make_conn(asr_language="zh")
        conn.loop = asyncio.get_running_loop()
        tts, fake_session, captured_payloads = _make_mock_ovs_tts(language="中文")
        tts.conn = conn
        tts.current_sentence_id = "s9-round"
        conn.sentence_id = "s9-round"
        conn.tts = tts

        await handleHelloMessage(
            conn,
            {
                "type": "hello",
                "version": 1,
                "language": "en",
                "features": {"ui_selector": True},
            },
        )
        assert conn.tts.language == "English"

        # 模拟工具返回 3 候选澄清契约
        tool_raw = json.dumps(
            {
                "ok": False,
                "say_kind": "ask",
                "data": {
                    "candidates": [
                        {"label": "螺母 M4", "sku": "NUT-M4", "stock": 146, "location": "F1-02"},
                        {"label": "树莓派 CM4 模组", "sku": "RPI-CM4", "stock": 12, "location": "A2-01"},
                        {"label": "螺栓 M4x12", "sku": "BOLT-M4X12", "stock": 378, "location": "F1-03"},
                    ]
                },
            },
            ensure_ascii=False,
        )
        handled = conn._capture_selection_from_tool_results(
            [
                (
                    ActionResponse(action=Action.REQLLM, result=tool_raw),
                    {"name": "stock_out", "arguments": '{"quantity": 1}'},
                )
            ],
            current_sentence_id="s9-round",
        )
        await asyncio.sleep(0.01)
        assert handled is True

        # 验证推给设备的 self.ui.show_options 为英文标题与 cancel_label="Cancel"
        ui_msgs = [
            json.loads(m)
            for m in conn.websocket.sent
            if json.loads(m).get("type") == "mcp"
        ]
        assert len(ui_msgs) == 1
        rpc = ui_msgs[0]["payload"]
        assert rpc["method"] == "tools/call"
        assert rpc["params"]["name"] == "self.ui.show_options"
        ui_args = rpc["params"]["arguments"]
        assert ui_args["cancel_label"] == "Cancel"
        assert not re.search(r"[\u4e00-\u9fff]", ui_args["title"])
        assert "Select an option" in ui_args["title"]

        # 验证语音选单提示为英文
        spoken_prompt = _drain_spoken_texts(conn.tts)
        assert len(spoken_prompt) == 1
        assert "There are 3 options:" in spoken_prompt[0]
        assert "Select on screen or say the number." in spoken_prompt[0]

        # 验证英文回复经 Matcha OVS TTS 发送前展开 146 / F1-02，且字幕保留原文
        with patch.object(ovs_tts_mod.aiohttp, "ClientSession", fake_session):
            await conn.tts.text_to_speak("Stock is 146 packs at F1-02")

        assert captured_payloads[-1]["text"] == (
            "Stock is one hundred forty six packs at F one dash zero two"
        )
        first_sub = conn.tts.tts_audio_queue.get_nowait()
        assert first_sub[0] == SentenceType.FIRST
        assert first_sub[2] == "Stock is 146 packs at F1-02"

    asyncio.run(_run())


def test_s10_hello_en_hides_get_domain_vocabulary_and_filters_for_ovs():
    """S10: hello.language='en' 下隐藏 get_domain_vocabulary，但内部拉取并过滤纯 ASCII/型号传 OVS。"""
    async def _run():
        clear_vocab_cache()
        conn = _make_conn(asr_language="zh")
        conn.loop = asyncio.get_running_loop()

        await handleHelloMessage(conn, {"type": "hello", "language": "en"})

        mcp_client = MCPEndpointClient(conn, endpoint_url="ws://127.0.0.1:9710/mcp")
        for tname in ("get_domain_vocabulary", "query_stock", "stock_out"):
            await mcp_client.add_tool(
                {
                    "name": tname,
                    "description": f"tool {tname}",
                    "inputSchema": {"type": "object", "properties": {}, "required": []},
                }
            )
        await mcp_client.set_ready(True)
        conn.mcp_endpoint_client = mcp_client

        tm = ToolManager(conn)
        tm.register_executor(ToolType.MCP_ENDPOINT, MCPEndpointExecutor(conn))
        exposed = [d["function"]["name"] for d in tm.get_function_descriptions()]
        assert "get_domain_vocabulary" not in exposed
        assert "query_stock" in exposed and "stock_out" in exposed

        async def _fake_call(client, name, args="{}", timeout=8):
            return json.dumps(
                {"data": {"terms": ["螺母 M4", "树莓派 CM4 模组", "螺栓 M4x12", "六角螺母"]}},
                ensure_ascii=False,
            )

        with patch(
            "core.providers.tools.mcp_endpoint.mcp_endpoint_handler.call_mcp_endpoint_tool",
            side_effect=_fake_call,
        ):
            terms = await fetch_and_apply_domain_vocabulary(mcp_client)
        await asyncio.sleep(0)

        assert len(terms) == 4
        assert len(conn.asr.config_updates) >= 1
        _, lang_sent, ctx_sent = conn.asr.config_updates[-1]
        assert lang_sent == "en"
        assert "M4" in ctx_sent and "CM4" in ctx_sent and "M4x12" in ctx_sent
        assert not re.search(r"[\u4e00-\u9fff]", ctx_sent)
        clear_vocab_cache()

    asyncio.run(_run())


# ===========================================================================
# 6. 真机实测暴露的 4 处英文模式中文泄漏回归测试
# ===========================================================================
def test_leak1_prompt_neutralization_top_bottom_policy_idempotency_and_en_fewshot():
    """泄漏 1 回归：中和中文硬约束 + 顶底双向强约束幂等 + prompts_by_language + 英文 few-shot 替换无残留。"""
    zh_prompt = (
        "你是仓库中文语音助手，全程使用中文回答，请用中文回复。\n"
        "<output_language_directive>\n"
        "CRITICAL OUTPUT-LANGUAGE RULE\n"
        "You MUST write EVERY response in 中文, regardless of the language the user speaks.\n"
        "</output_language_directive>\n"
        "<context>\n当前时间：{{current_time}}\n</context>"
    )

    en_prompt = apply_language_directive_to_prompt(zh_prompt, "en")
    assert "全程使用中文回答" not in en_prompt
    assert "请用中文回复" not in en_prompt
    assert "中文语音助手" not in en_prompt
    assert "write EVERY response in 中文" not in en_prompt
    assert "write EVERY response in English" in en_prompt
    assert en_prompt.startswith("<language_policy>")
    assert en_prompt.count("<language_policy>") == 2  # 顶部 + 底部(<context>前)
    assert "NEVER output Chinese characters" in en_prompt

    # 幂等性：重复调用不叠加
    en_prompt_2 = apply_language_directive_to_prompt(en_prompt, "en")
    assert en_prompt_2 == en_prompt
    assert en_prompt_2.count("<language_policy>") == 2

    # 部署级 prompts_by_language / prompt_en 优先并保留 <context>
    custom_en = apply_language_directive_to_prompt(
        zh_prompt, "en", prompts_by_language={"en": "You are a concise warehouse voice assistant."}
    )
    assert custom_en.startswith("You are a concise warehouse voice assistant.")
    assert "<context>" in custom_en

    # 真实 ConnectionHandler：先注入中文 few-shot，收到 hello.language="en" 后替换为纯英文 few-shot 无残留
    async def _run():
        conn = _make_conn(
            asr_language="zh",
            prompt=zh_prompt,
        )
        conn.loop = asyncio.get_running_loop()
        conn.intent_type = "function_call"
        conn.func_handler = SimpleNamespace(
            get_functions=lambda: [
                {"type": "function", "function": {"name": "handle_exit_intent", "parameters": {}}},
                {"type": "function", "function": {"name": "query_stock", "parameters": {}}},
            ]
        )

        # 初始中文模式注入中文 few-shot
        conn._inject_tool_call_fewshot()
        zh_temp = [m for m in conn.dialogue.dialogue if m.is_temporary]
        assert any("给我讲个故事吧" in (m.content or "") for m in zh_temp)
        assert any("已直接回复" in (m.content or "") for m in zh_temp)

        # 切英文后：所有中文 temporary few-shot 被清空并替换为纯英文版本
        await handleHelloMessage(conn, {"type": "hello", "language": "en"})
        en_temp = [m for m in conn.dialogue.dialogue if m.is_temporary]
        assert len(en_temp) >= 5
        for m in en_temp:
            text_blob = (m.content or "") + json.dumps(m.tool_calls or [], ensure_ascii=False)
            assert not re.search(r"[\u4e00-\u9fff]", text_blob), f"英文 few-shot 不应含汉字: {text_blob!r}"
        assert any("Tell me a short story." in (m.content or "") for m in en_temp)
        assert any("Replied directly" in (m.content or "") for m in en_temp)
        assert "全程使用中文回答" not in conn.prompt
        assert conn.prompt.startswith("<language_policy>")

    asyncio.run(_run())


def test_leak2_ui_select_en_translates_chinese_tool_say_via_llm_while_zh_stays_0ms():
    """泄漏 2 回归：en 模式 ui_select 收到中文工具 say 时转交 LLM 英文汇总；zh 模式仍 0ms 直播。"""

    class _FakeFuncHandler:
        def __init__(self, raw_result):
            self.raw_result = raw_result
            self.called = []

        def get_functions(self):
            return [
                {
                    "type": "function",
                    "function": {
                        "name": "query_stock",
                        "parameters": {
                            "type": "object",
                            "properties": {"product_name": {"type": "string"}},
                            "required": ["product_name"],
                        },
                    },
                }
            ]

        async def handle_llm_function_call(self, conn, tool_call_data):
            self.called.append(tool_call_data)
            return ActionResponse(action=Action.REQLLM, result=self.raw_result)

    zh_tool_json = json.dumps(
        {"ok": True, "say": "螺栓 M4x12当前库存377包，共1个批次，位于F1-01。"},
        ensure_ascii=False,
    )
    en_tool_json = json.dumps(
        {"ok": True, "say": "M4x12 bolts have 377 packs in stock at F1-01."},
        ensure_ascii=False,
    )

    # 1) en 模式 + 中文 tool say -> 转交 LLM 英文汇总（不直接播中文），记录英文 Selected option
    async def _run_en_zh_say():
        conn = _make_conn(
            asr_language="zh",
            llm_reply="M4x12 bolts have 377 packs in stock at F1-01.",
        )
        conn.loop = asyncio.get_running_loop()
        conn.func_handler = _FakeFuncHandler(zh_tool_json)
        await handleHelloMessage(conn, {"type": "hello", "language": "en"})

        conn._pending_selection = {
            "id": "sel_leak2_en",
            "action": "query_stock",
            "base_args": {},
            "options": [
                {"label": "螺母 M4", "sku": "NUT-M4"},
                {"label": "树莓派 CM4 模组", "sku": "RPI-CM4"},
                {"label": "螺栓 M4x12", "sku": "BOLT-M4X12"},
            ],
            "created_at": 10**12,
        }
        # handle_ui_select_event 内部会 run_coroutine_threadsafe(..., conn.loop).result()，
        # 在独立线程中执行模拟真实 worker 线程行为
        await asyncio.to_thread(
            conn.handle_ui_select_event,
            {"type": "ui_select", "id": "sel_leak2_en", "action": "select", "index": 2},
        )

        # 用户选择文案用英文而非“选择第3个”
        user_msgs = [m.content for m in conn.dialogue.dialogue if m.role == "user"]
        assert "Selected option 3: 螺栓 M4x12" in user_msgs
        assert not any("选择第" in (u or "") for u in user_msgs)

        # 走了一次 LLM 翻译汇总
        assert len(conn.llm.calls) == 1
        queue_items = []
        while not conn.tts.tts_text_queue.empty():
            queue_items.append(conn.tts.tts_text_queue.get_nowait())
        spoken_texts = [
            it.content_detail
            for it in queue_items
            if it.content_type == ContentType.TEXT and it.content_detail
        ]
        assert spoken_texts == ["M4x12 bolts have 377 packs in stock at F1-01."]
        assert not any(re.search(r"[\u4e00-\u9fff]", t) for t in spoken_texts)
        assert queue_items[-1].sentence_type == SentenceType.LAST

    asyncio.run(_run_en_zh_say())

    # 2) zh 模式 + 中文 tool say -> 0ms 直接播报，0 次 LLM 调用
    async def _run_zh_0ms():
        conn = _make_conn(asr_language="zh")
        conn.loop = asyncio.get_running_loop()
        conn.func_handler = _FakeFuncHandler(zh_tool_json)
        await handleHelloMessage(conn, {"type": "hello", "language": "zh"})

        conn._pending_selection = {
            "id": "sel_leak2_zh",
            "action": "query_stock",
            "base_args": {},
            "options": [{"label": "螺栓 M4x12", "sku": "BOLT-M4X12"}],
            "created_at": 10**12,
        }
        await asyncio.to_thread(
            conn.handle_ui_select_event,
            {"type": "ui_select", "id": "sel_leak2_zh", "action": "select", "index": 0},
        )
        assert len(conn.llm.calls) == 0
        spoken = _drain_spoken_texts(conn.tts)
        assert spoken == ["螺栓 M4x12当前库存377包，共1个批次，位于F1-01。"]

    asyncio.run(_run_zh_0ms())

    # 3) en 模式 + 纯英文 tool say -> 仍 0ms 直接播报，0 次 LLM 调用
    async def _run_en_pure_en_say():
        conn = _make_conn(asr_language="zh")
        conn.loop = asyncio.get_running_loop()
        conn.func_handler = _FakeFuncHandler(en_tool_json)
        await handleHelloMessage(conn, {"type": "hello", "language": "en"})

        conn._pending_selection = {
            "id": "sel_leak2_en_direct",
            "action": "query_stock",
            "base_args": {},
            "options": [{"label": "Bolt M4x12", "sku": "BOLT-M4X12"}],
            "created_at": 10**12,
        }
        await asyncio.to_thread(
            conn.handle_ui_select_event,
            {"type": "ui_select", "id": "sel_leak2_en_direct", "action": "select", "index": 0},
        )
        assert len(conn.llm.calls) == 0
        assert _drain_spoken_texts(conn.tts) == [
            "M4x12 bolts have 377 packs in stock at F1-01."
        ]

    asyncio.run(_run_en_pure_en_say())


def test_leak3_check_wakeup_words_en_skips_chinese_wav_cache():
    """泄漏 3 回归：en 模式下唤醒词跳过中文预录 WAV 缓存，直接经 conn.tts 播英文应答。"""
    async def _run():
        conn = _make_conn(
            asr_language="zh",
            extra_config={
                "enable_wakeup_words_response_cache": True,
                "wakeup_words": ["你好小智"],
            },
        )
        conn.loop = asyncio.get_running_loop()
        await handleHelloMessage(conn, {"type": "hello", "language": "en"})

        with patch("core.handle.helloHandle.audio_to_data") as mock_wav_load:
            handled = await checkWakeupWords(conn, "你好小智")

        assert handled is True
        assert mock_wav_load.call_count == 0
        assert conn.tts.spoken_one_sentence == ["I'm here, ready for your command."]
        assistant_msgs = [m.content for m in conn.dialogue.dialogue if m.role == "assistant"]
        assert assistant_msgs[-1] == "I'm here, ready for your command."
        assert not re.search(r"[\u4e00-\u9fff]", assistant_msgs[-1])

    asyncio.run(_run())


def test_leak4_llm_error_fallback_localized_in_english_mode():
    """泄漏 4 回归：en 模式下 LLM 异常兜底播英文，不再说中文“主人，小智现在有点忙”。"""

    class _ExplodingLLM:
        def response(self, session_id, messages, **kw):
            raise RuntimeError("upstream LLM 500")

        def response_with_functions(self, session_id, messages, functions=None, **kw):
            raise RuntimeError("upstream LLM 500")

    async def _run():
        # en 模式 -> 英文兜底
        conn_en = _make_conn(asr_language="zh")
        conn_en.loop = asyncio.get_running_loop()
        conn_en.llm = _ExplodingLLM()
        await handleHelloMessage(conn_en, {"type": "hello", "language": "en"})

        conn_en.chat("Hello")
        assert conn_en.tts.spoken_one_sentence == [
            "Sorry, I'm a bit busy right now. Please try again in a moment."
        ]
        assert not re.search(r"[\u4e00-\u9fff]", conn_en.tts.spoken_one_sentence[0])

        # zh 模式 -> 保持中文兜底
        conn_zh = _make_conn(asr_language="zh")
        conn_zh.loop = asyncio.get_running_loop()
        conn_zh.llm = _ExplodingLLM()
        await handleHelloMessage(conn_zh, {"type": "hello", "language": "zh"})

        conn_zh.chat("你好")
        assert len(conn_zh.tts.spoken_one_sentence) == 1
        assert "忙" in conn_zh.tts.spoken_one_sentence[0]

    asyncio.run(_run())


# ===========================================================================
# 7. 真机实测（J4012 + SenseCAP Watcher）暴露的 3 个问题回归测试
# ===========================================================================
def test_fix1a_prompt_manager_language_override_template_and_cache_isolation():
    """修复 1a：英文 prompt_en 经 agent-base-prompt.txt 模板渲染，保留 <tool_and_knowledge> 且不污染中文缓存。"""
    from config.local_overrides import LOCAL_AUTHORITATIVE_KEYS, apply_local_overrides
    from core.utils.prompt_manager import PromptManager

    # 校验 local_overrides 白名单包含新配置键
    for key in (
        "tool_call_fewshots",
        "tool_call_fewshots_en",
        "llm_prefix_warmup_wait_device_mcp_sec",
        "raw_tool_leak_reply",
        "raw_tool_leak_reply_en",
    ):
        assert key in LOCAL_AUTHORITATIVE_KEYS, f"missing key in whitelist: {key}"
    merged = apply_local_overrides(
        {}, {"tool_call_fewshots_en": [{"tool_name": "query_stock"}], "llm_prefix_warmup_wait_device_mcp_sec": 2.0}
    )
    assert merged["llm_prefix_warmup_wait_device_mcp_sec"] == 2.0
    assert merged["tool_call_fewshots_en"] == [{"tool_name": "query_stock"}]

    # 构造带原生中/英 Jinja2 分支的模板（模拟 J4012 线上 agent-base-prompt.txt）
    bilingual_tpl = (
        "<identity>\n{{base_prompt}}\n</identity>\n"
        "{%- if language == 'English' or language == 'en' %}\n"
        "<core_rules>EN_CORE_RULES</core_rules>\n"
        "<output_language_directive>Reply strictly in {{language}}.</output_language_directive>\n"
        "<tts_format_constraints>EN_TTS_RULES</tts_format_constraints>\n"
        "<tool_and_knowledge>EN_TOOL_RULES</tool_and_knowledge>\n"
        "{%- else %}\n"
        "<core_rules>ZH_CORE_RULES</core_rules>\n"
        "<output_language_directive>请使用{{language}}回答。</output_language_directive>\n"
        "<tts_format_constraints>ZH_TTS_RULES</tts_format_constraints>\n"
        "<tool_and_knowledge>ZH_TOOL_RULES</tool_and_knowledge>\n"
        "{%- endif %}\n"
        "<context>\n{{current_time}}\n</context>"
    )

    class _FakeCache:
        def __init__(self):
            self.store = {}

        def get(self, ctype, key):
            return self.store.get((ctype, key))

        def set(self, ctype, key, val):
            self.store[(ctype, key)] = val

    fake_cache = _FakeCache()
    pm = PromptManager.__new__(PromptManager)
    pm.config = {"selected_module": {"TTS": "OVS"}, "TTS": {"OVS": {"language": "中文"}}}
    pm.logger = setup_logging()
    pm.base_prompt_template = bilingual_tpl
    pm.cache_manager = fake_cache
    pm.CacheType = SimpleNamespace(
        DEVICE_PROMPT="device_prompt", LOCATION="location", WEATHER="weather"
    )
    pm.context_data = ""

    zh_persona = "你是仓库语音助手小智。"
    en_persona = "You are Xiaozhi, a concise warehouse voice assistant."

    # 1) 直接测试 PromptManager 缓存隔离与 language_override
    out_zh = pm.build_enhanced_prompt(zh_persona, "dev-iso-1")
    out_en = pm.build_enhanced_prompt(en_persona, "dev-iso-1", language_override="en")
    assert "ZH_CORE_RULES" in out_zh and "ZH_TOOL_RULES" in out_zh
    assert "EN_CORE_RULES" in out_en and "EN_TOOL_RULES" in out_en
    assert en_persona in out_en
    assert zh_persona not in out_en
    assert "Reply strictly in English." in out_en
    assert fake_cache.get("device_prompt", "device_prompt:dev-iso-1:zh") == out_zh
    assert fake_cache.get("device_prompt", "device_prompt:dev-iso-1:en") == out_en

    # 2) 通过 ConnectionHandler 全链路切换（hello.language="en" -> _init_prompt_enhancement -> 切回 zh）
    async def _run():
        conn = _make_conn(
            asr_language="zh",
            prompt=zh_persona,
            extra_config={"prompt": zh_persona, "prompt_en": en_persona},
        )
        conn.loop = asyncio.get_running_loop()
        conn.device_id = "dev-iso-2"
        conn.client_ip = None
        conn.prompt_manager = pm
        conn.prompt_manager.update_context_info = lambda *a, **kw: None

        await handleHelloMessage(conn, {"type": "hello", "language": "en"})
        assert en_persona in conn.prompt
        assert "<core_rules>EN_CORE_RULES</core_rules>" in conn.prompt
        assert "<tool_and_knowledge>EN_TOOL_RULES</tool_and_knowledge>" in conn.prompt
        assert "<tts_format_constraints>EN_TTS_RULES</tts_format_constraints>" in conn.prompt
        assert "Reply strictly in English." in conn.prompt
        assert zh_persona not in conn.prompt

        # _init_prompt_enhancement 在 hello.language="en" 后运行，不能冲掉英文模板
        conn._init_prompt_enhancement()
        assert "<tool_and_knowledge>EN_TOOL_RULES</tool_and_knowledge>" in conn.prompt
        assert en_persona in conn.prompt
        assert "ZH_TOOL_RULES" not in conn.prompt

        # 切回中文：恢复中文完整模板，且英文缓存未被覆盖
        conn._apply_bilingual_language("zh")
        assert "<tool_and_knowledge>ZH_TOOL_RULES</tool_and_knowledge>" in conn.prompt
        assert zh_persona in conn.prompt
        assert fake_cache.get("device_prompt", "device_prompt:dev-iso-2:en") is not None
        assert "EN_TOOL_RULES" in fake_cache.get("device_prompt", "device_prompt:dev-iso-2:en")
        assert "ZH_TOOL_RULES" in fake_cache.get("device_prompt", "device_prompt:dev-iso-2:zh")

    asyncio.run(_run())


def test_fix1b_raw_malformed_json_tool_leak_guard():
    """修复 1b：畸形裸 JSON（含实测样本）绝不进 TTS，支持 1 次重试与本地化兜底，且正常对话 0 延迟不误杀。"""
    from core.utils.write_guard import (
        is_potential_raw_tool_call_prefix,
        is_raw_tool_call_leak,
    )

    # 检测器矩阵
    leak_samples = [
        '{"functionname": "querystock, arguments": {"product_name": "M4"}}',
        '{"function_name": "query_stock", "arguments": {"product_name": "M4"}}',
        '{functionName: "get_info", args: {}}',
        '{"name": "query_stock", "arguments": {"product_name": "M4"}}',
        '{"name": "query_stock, arguments": {"product_name": "M4"}}',
        '<tool_call>{"name": "query_stock", "arguments": {"x": 1}}</tool_call>',
        '```json\n{"function_name": "query_stock", "arguments": {}}\n```',
    ]
    for s in leak_samples:
        assert is_raw_tool_call_leak(s) is True, f"should detect leak: {s!r}"
        assert is_potential_raw_tool_call_prefix(s) is True, f"should hold prefix: {s!r}"

    safe_samples = [
        "Sure! M4 bolts have 377 packs in stock at F1-01.",
        "The function name you asked about takes two arguments.",
        "螺栓 M4 目前有 377 包，位于 F1-01。",
        "There are <5 packs left in the bin.",
    ]
    for s in safe_samples:
        assert is_raw_tool_call_leak(s) is False, f"false positive leak: {s!r}"
        assert is_potential_raw_tool_call_prefix(s) is False, f"false positive prefix: {s!r}"

    real_sample = '{"functionname": "querystock, arguments": {"product_name": "M4"}}'

    class _SeqLLM:
        def __init__(self, responses):
            self._responses = list(responses)
            self.calls = []

        def response_with_functions(self, session_id, messages, functions=None, **kw):
            self.calls.append((list(messages), functions))
            seq = self._responses.pop(0)
            for item in seq:
                yield item

    class _SimpleToolHandler:
        def get_functions(self):
            return [
                {
                    "type": "function",
                    "function": {
                        "name": "query_stock",
                        "description": "query stock",
                        "parameters": {
                            "type": "object",
                            "properties": {"product_name": {"type": "string"}},
                            "required": ["product_name"],
                        },
                    },
                }
            ]

        async def handle_llm_function_call(self, conn, tc):
            return ActionResponse(action=Action.REQLLM, result='{"ok": true, "say": "377 packs of M4."}')

    async def _run():
        # Case 1: 首轮分块吐实测畸形裸 JSON，重试恢复为正常英文回复 -> 裸 JSON 绝不进 TTS
        conn1 = _make_conn(asr_language="zh")
        conn1.loop = asyncio.get_running_loop()
        conn1.intent_type = "function_call"
        conn1.func_handler = _SimpleToolHandler()
        await handleHelloMessage(conn1, {"type": "hello", "language": "en"})
        conn1.llm = _SeqLLM([
            [(real_sample[:12], None), (real_sample[12:], None)],
            [("M4 bolts have 377 packs in stock.", None)],
        ])
        conn1.chat("Check stock of M4.")
        spoken1 = _drain_spoken_texts(conn1.tts)
        assert spoken1 == ["M4 bolts have 377 packs in stock."]
        assert not any("functionname" in t or "{" in t for t in spoken1)
        assert len(conn1.llm.calls) == 2  # 仅重试 1 次
        # 重试消息应带英文纠错 system 提示
        retry_sys = conn1.llm.calls[1][0][-1]
        assert retry_sys["role"] == "system" and "structured tool_calls" in retry_sys["content"]

        # Case 2: 首轮吐畸形裸 JSON，重试仍然吐裸 JSON -> 返回英文兜底话术，最多重试 1 次
        conn2 = _make_conn(asr_language="zh")
        conn2.loop = asyncio.get_running_loop()
        conn2.intent_type = "function_call"
        conn2.func_handler = _SimpleToolHandler()
        await handleHelloMessage(conn2, {"type": "hello", "language": "en"})
        conn2.llm = _SeqLLM([
            [(real_sample, None)],
            [(real_sample, None)],
        ])
        conn2.chat("Check stock of M4.")
        spoken2 = _drain_spoken_texts(conn2.tts)
        assert spoken2 == ["Sorry, I couldn't complete that request just now. Please try again."]
        assert len(conn2.llm.calls) == 2

        # Case 3: 中文模式重试仍失败 -> 中文兜底话术
        conn3 = _make_conn(asr_language="zh")
        conn3.loop = asyncio.get_running_loop()
        conn3.intent_type = "function_call"
        conn3.func_handler = _SimpleToolHandler()
        await handleHelloMessage(conn3, {"type": "hello", "language": "zh"})
        conn3.llm = _SeqLLM([
            [(real_sample, None)],
            [(real_sample, None)],
        ])
        conn3.chat("查一下M4")
        spoken3 = _drain_spoken_texts(conn3.tts)
        assert spoken3 == ["抱歉，刚才没处理好，请再说一遍。"]
        assert len(conn3.llm.calls) == 2

        # Case 4: 首轮吐畸形裸 JSON，重试改为合法结构化 tool_call -> 正常执行工具并回答
        fake_tc = SimpleNamespace(
            index=0,
            id="tc_ok_1",
            function=SimpleNamespace(name="query_stock", arguments='{"product_name": "M4"}'),
        )
        conn4 = _make_conn(asr_language="zh")
        conn4.loop = asyncio.get_running_loop()
        conn4.read_config_from_api = False
        conn4.need_bind = False
        conn4.intent_type = "function_call"
        conn4.func_handler = _SimpleToolHandler()
        await handleHelloMessage(conn4, {"type": "hello", "language": "en"})
        conn4.llm = _SeqLLM([
            [(real_sample, None)],
            [("", [fake_tc])],
            [("There are 377 packs of M4.", None)],
        ])
        await asyncio.to_thread(conn4.chat, "Check stock of M4.")
        spoken4 = _drain_spoken_texts(conn4.tts)
        assert not any("functionname" in t or "querystock" in t for t in spoken4)
        assert any("377 packs of M4" in t for t in spoken4)

        # Case 4b: 畸形 <tool_call> 标签（未解析为结构化调用）同样绝不进 TTS / dialogue，走重试或兜底
        conn4b = _make_conn(asr_language="zh")
        conn4b.loop = asyncio.get_running_loop()
        conn4b.intent_type = "function_call"
        conn4b.func_handler = _SimpleToolHandler()
        await handleHelloMessage(conn4b, {"type": "hello", "language": "en"})
        conn4b.llm = _SeqLLM([
            [('<tool_call>{"functionname": "bad_json', None)],
            [('<tool_call>{"functionname": "bad_json', None)],
        ])
        conn4b.chat("Check stock of M4.")
        spoken4b = _drain_spoken_texts(conn4b.tts)
        assert spoken4b == ["Sorry, I couldn't complete that request just now. Please try again."]
        assert not any("tool_call" in (m.content or "") for m in conn4b.dialogue.dialogue)

        # Case 5: 正常纯文本回复（含首字流式）0 延迟直推，不缓冲
        conn5 = _make_conn(asr_language="zh")
        conn5.loop = asyncio.get_running_loop()
        conn5.intent_type = "function_call"
        conn5.func_handler = _SimpleToolHandler()
        await handleHelloMessage(conn5, {"type": "hello", "language": "en"})
        seen_during_stream = []

        def _stream_normal():
            yield ("Sure, ", None)
            # 第一块必须在流尚未结束前就已经入 TTS 队列（0 延迟）
            seen_during_stream.append(conn5.tts.tts_text_queue.qsize())
            yield ("here is your answer.", None)

        res = conn5._consume_llm_stream(
            _stream_normal(),
            conn5._build_llm_functions(),
            "sid-normal",
            guard_raw_tool_leak=True,
        )
        assert seen_during_stream == [1]
        assert res["held_for_leak"] is False

        # Case 6: 以 '<' 开头但非 '<tool_call'（如 '<5 packs left'）立即释放不误杀
        conn6 = _make_conn(asr_language="zh")
        conn6.loop = asyncio.get_running_loop()
        conn6.intent_type = "function_call"
        conn6.func_handler = _SimpleToolHandler()
        res6 = conn6._consume_llm_stream(
            [("<", None), ("5 packs left.", None)],
            conn6._build_llm_functions(),
            "sid-lt",
            guard_raw_tool_leak=True,
        )
        assert res6["held_for_leak"] is False
        assert _drain_spoken_texts(conn6.tts) == ["<5 packs left."]

    asyncio.run(_run())


def test_fix2_prefix_warmup_waits_for_device_mcp_and_cancels_on_chat():
    """修复 2：features.mcp=True 且设备 MCP 未就绪时不抢跑 tools=10，就绪后仅预热一次，超时兜底，chat() 取消挂起预热。"""

    class _FakeMCPClient:
        def __init__(self, ready=False):
            self.ready = ready

        async def is_ready(self):
            return self.ready

    async def _run():
        # 1) 设备 MCP 晚于服务端 MCP 就绪 -> 不抢跑，最终只预热一次
        conn = _make_conn(
            asr_language="zh",
            extra_config={
                "llm_prefix_warmup_enabled": True,
                "llm_prefix_warmup_debounce_sec": 0.08,
                "llm_prefix_warmup_wait_device_mcp_sec": 1.0,
            },
        )
        conn.loop = asyncio.get_running_loop()
        conn.features = {"mcp": True}
        conn.mcp_client = _FakeMCPClient(ready=False)
        conn._llm_prefix_warmup_task = None
        conn._llm_prefix_warmup_lock = threading.Lock()
        conn._llm_prefix_warmup_pending = False
        warmed = []
        conn._warm_llm_prefix = lambda reason: warmed.append((reason, conn.mcp_client.ready))

        # 服务端 MCP 先到（tools=10），设备 MCP 仍未 ready
        conn._schedule_llm_prefix_warmup("tools_changed")
        await asyncio.sleep(0.25)
        assert warmed == [], f"设备 MCP 未就绪时不应抢跑预热: {warmed}"

        # 设备 MCP 就绪（+5 tools -> tools=15）并触发 tools_changed
        conn.mcp_client.ready = True
        conn._schedule_llm_prefix_warmup("tools_changed")
        await asyncio.sleep(0.2)
        assert warmed == [("tools_changed", True)], warmed

        # 2) 设备 MCP 一直不就绪 -> 超过上限后兜底预热一次
        conn_to = _make_conn(
            asr_language="zh",
            extra_config={
                "llm_prefix_warmup_enabled": True,
                "llm_prefix_warmup_debounce_sec": 0.05,
                "llm_prefix_warmup_wait_device_mcp_sec": 0.15,
            },
        )
        conn_to.loop = asyncio.get_running_loop()
        conn_to.features = {"mcp": True}
        conn_to.mcp_client = _FakeMCPClient(ready=False)
        conn_to._llm_prefix_warmup_task = None
        conn_to._llm_prefix_warmup_lock = threading.Lock()
        conn_to._llm_prefix_warmup_pending = False
        warmed_to = []
        conn_to._warm_llm_prefix = lambda reason: warmed_to.append(reason)

        conn_to._schedule_llm_prefix_warmup("tools_changed")
        await asyncio.sleep(0.35)
        assert warmed_to == ["tools_changed"], warmed_to

        # 3) 无 features.mcp -> 零额外等待，按原去抖直接预热
        conn_nomcp = _make_conn(
            asr_language="zh",
            extra_config={
                "llm_prefix_warmup_enabled": True,
                "llm_prefix_warmup_debounce_sec": 0.05,
                "llm_prefix_warmup_wait_device_mcp_sec": 2.0,
            },
        )
        conn_nomcp.loop = asyncio.get_running_loop()
        conn_nomcp.features = {"emoji": False}
        conn_nomcp._llm_prefix_warmup_task = None
        conn_nomcp._llm_prefix_warmup_lock = threading.Lock()
        conn_nomcp._llm_prefix_warmup_pending = False
        warmed_nomcp = []
        conn_nomcp._warm_llm_prefix = lambda reason: warmed_nomcp.append(reason)

        conn_nomcp._schedule_llm_prefix_warmup("tools_changed")
        await asyncio.sleep(0.15)
        assert warmed_nomcp == ["tools_changed"], warmed_nomcp

        # 4) chat() 开始时立即取消挂起的预热任务
        conn_cancel = _make_conn(
            asr_language="zh",
            extra_config={
                "llm_prefix_warmup_enabled": True,
                "llm_prefix_warmup_debounce_sec": 0.5,
                "llm_prefix_warmup_wait_device_mcp_sec": 1.0,
            },
        )
        conn_cancel.loop = asyncio.get_running_loop()
        conn_cancel.features = {"mcp": True}
        conn_cancel.mcp_client = _FakeMCPClient(ready=False)
        conn_cancel._llm_prefix_warmup_task = None
        conn_cancel._llm_prefix_warmup_lock = threading.Lock()
        conn_cancel._llm_prefix_warmup_pending = False
        warmed_cancel = []
        conn_cancel._warm_llm_prefix = lambda reason: warmed_cancel.append(reason)

        conn_cancel._schedule_llm_prefix_warmup("tools_changed")
        await asyncio.sleep(0.05)
        pending_task = conn_cancel._llm_prefix_warmup_task
        assert pending_task is not None and not pending_task.done()

        conn_cancel.chat("你好")
        await asyncio.sleep(0.05)
        assert pending_task.cancelled() or pending_task.done()
        assert warmed_cancel == []

    asyncio.run(_run())


def test_fix3_vocab_ttl_cache_hydrates_on_reconnect_handshake_and_logs():
    """修复 3：TTL 缓存命中后新连接握手期即可拿到非空 asr_ctx_len（en 仅 ASCII，zh 含中文，auto 恒为 0）。"""
    from loguru import logger as loguru_logger

    clear_vocab_cache()
    ep = "ws://127.0.0.1:9999/mcp-test-fix3"
    terms = ["螺栓 M4x12", "树莓派 CM4 模组", "伺服电机 400W", "温湿度传感器 SHT30", "六角螺母"]
    set_cached_vocabulary(ep, terms)

    captured_logs = []
    sink_id = loguru_logger.add(lambda m: captured_logs.append(str(m)), level="INFO")
    try:
        async def _run():
            # 1) en 重连：hello.language="en" 握手期立即命中 TTL 缓存，仅含 ASCII 词元
            conn_en = _make_conn(asr_language="auto", extra_config={"mcp_endpoint": ep})
            conn_en.loop = asyncio.get_running_loop()
            captured_logs.clear()
            await handleHelloMessage(conn_en, {"type": "hello", "language": "en"})
            await asyncio.sleep(0)

            en_ctx = conn_en.get_effective_asr_context("en")
            assert en_ctx != ""
            for tok in ("M4x12", "CM4", "400W", "SHT30"):
                assert tok in en_ctx, f"missing {tok} in {en_ctx!r}"
            assert not re.search(r"[\u4e00-\u9fff]", en_ctx)
            assert any("asr_ctx_len=" in line and "asr_ctx_len=0)" not in line for line in captured_logs), captured_logs

            # 2) zh 重连：hello.language="zh" 握手期立即命中 TTL 缓存，含中文全词表
            conn_zh = _make_conn(asr_language="auto", extra_config={"mcp_endpoint": ep})
            conn_zh.loop = asyncio.get_running_loop()
            captured_logs.clear()
            await handleHelloMessage(conn_zh, {"type": "hello", "language": "zh"})
            await asyncio.sleep(0)

            zh_ctx = conn_zh.get_effective_asr_context("zh")
            assert "螺栓 M4x12" in zh_ctx and "六角螺母" in zh_ctx
            assert any("asr_ctx_len=" in line and "asr_ctx_len=0)" not in line for line in captured_logs), captured_logs

            # 3) auto 重连：严守零热词铁律，asr_ctx 恒为空串
            conn_auto = _make_conn(asr_language="auto", extra_config={"mcp_endpoint": ep})
            conn_auto.loop = asyncio.get_running_loop()
            await handleHelloMessage(conn_auto, {"type": "hello", "language": "auto"})
            await asyncio.sleep(0)
            assert conn_auto.get_effective_asr_language() == "auto"
            assert conn_auto.get_effective_asr_context() == ""
            assert conn_auto.get_effective_asr_context("auto") == ""

            # 4) set_domain_vocabulary 推送非空热词时记录 INFO 日志（含 lang 与 asr_ctx_len）
            captured_logs.clear()
            conn_en.set_domain_vocabulary(terms)
            assert any(
                "动态词表已推送至 OVS ASR" in line
                and "lang='en'" in line
                and f"asr_ctx_len={len(en_ctx)}" in line
                for line in captured_logs
            ), captured_logs

        asyncio.run(_run())
    finally:
        loguru_logger.remove(sink_id)
        clear_vocab_cache()


# ===========================================================================
# 8. 双层防中文回流护栏回归测试（Layer 1 近因提醒 + Layer 2 0-tools 翻译兜底）
# ===========================================================================
def test_cjk_backflow_layer1_tool_language_reminder():
    """Layer 1：非中文模式下 _execute_pending_selection 与 _handle_function_result 附加 [LANGUAGE REMINDER: ...]；中文或纯英文不附加。"""
    from core.utils.bilingual_session import build_tool_language_reminder

    # 其他非中文语种也通用生成
    ja_rem = build_tool_language_reminder("ja")
    assert "Japanese" in ja_rem and "LANGUAGE REMINDER" in ja_rem
    assert build_tool_language_reminder("zh") == ""
    assert build_tool_language_reminder("auto") == ""

    class _FakeFH:
        def __init__(self, raw_result):
            self.raw_result = raw_result

        def get_functions(self):
            return [
                {
                    "type": "function",
                    "function": {
                        "name": "query_stock",
                        "parameters": {
                            "type": "object",
                            "properties": {"product_name": {"type": "string"}},
                            "required": ["product_name"],
                        },
                    },
                }
            ]

        async def handle_llm_function_call(self, conn, tc):
            return ActionResponse(action=Action.REQLLM, result=self.raw_result)

    zh_json = json.dumps(
        {"ok": True, "say": "螺母 M4当前库存146包，共2个批次，位于F1-02。"},
        ensure_ascii=False,
    )
    en_json = json.dumps(
        {"ok": True, "say": "M4 nuts have 146 packs in stock at F1-02."},
        ensure_ascii=False,
    )

    async def _run():
        # 1) _execute_pending_selection (en + CJK tool result) -> 尾部追加英文提醒
        conn1 = _make_conn(
            asr_language="zh",
            llm_reply="M4 nuts have 146 packs in stock across 2 batches at F1-02.",
        )
        conn1.loop = asyncio.get_running_loop()
        conn1.func_handler = _FakeFH(zh_json)
        await handleHelloMessage(conn1, {"type": "hello", "language": "en"})
        conn1._pending_selection = {
            "id": "sel_cjk_l1",
            "action": "query_stock",
            "base_args": {},
            "options": [{"label": "螺母 M4", "sku": "NUT-M4"}],
            "created_at": 10**12,
        }
        await asyncio.to_thread(
            conn1.handle_ui_select_event,
            {"type": "ui_select", "id": "sel_cjk_l1", "action": "select", "index": 0},
        )
        tool_msgs1 = [m.content for m in conn1.dialogue.dialogue if m.role == "tool"]
        assert tool_msgs1 and "[LANGUAGE REMINDER: The session language is English." in tool_msgs1[-1]

        # 2) _handle_function_result (en + CJK tool result) -> 尾部追加英文提醒
        conn2 = _make_conn(
            asr_language="zh",
            llm_reply="M4 nuts have 146 packs in stock at F1-02.",
        )
        conn2.loop = asyncio.get_running_loop()
        conn2.func_handler = _FakeFH(zh_json)
        await handleHelloMessage(conn2, {"type": "hello", "language": "en"})
        conn2._handle_function_result(
            [(ActionResponse(action=Action.REQLLM, result=zh_json), {"id": "tc1", "name": "query_stock", "arguments": '{"product_name": "M4"}'})],
            depth=0,
            current_sentence_id="sid-l1-fn",
        )
        tool_msgs2 = [m.content for m in conn2.dialogue.dialogue if m.role == "tool"]
        assert tool_msgs2 and "[LANGUAGE REMINDER: The session language is English." in tool_msgs2[-1]

        # 3) 中文模式 + CJK tool result -> 不附加提醒
        conn3 = _make_conn(asr_language="zh", llm_reply="螺母M4还有146包。")
        conn3.loop = asyncio.get_running_loop()
        await handleHelloMessage(conn3, {"type": "hello", "language": "zh"})
        conn3._handle_function_result(
            [(ActionResponse(action=Action.REQLLM, result=zh_json), {"id": "tc2", "name": "query_stock", "arguments": '{}'})],
            depth=0,
            current_sentence_id="sid-l1-zh",
        )
        tool_msgs3 = [m.content for m in conn3.dialogue.dialogue if m.role == "tool"]
        assert tool_msgs3 and "LANGUAGE REMINDER" not in tool_msgs3[-1]

        # 4) 英文模式 + 纯英文 tool result -> 不附加提醒
        conn4 = _make_conn(asr_language="zh", llm_reply="146 packs in stock.")
        conn4.loop = asyncio.get_running_loop()
        await handleHelloMessage(conn4, {"type": "hello", "language": "en"})
        conn4._handle_function_result(
            [(ActionResponse(action=Action.REQLLM, result=en_json), {"id": "tc3", "name": "query_stock", "arguments": '{}'})],
            depth=0,
            current_sentence_id="sid-l1-en",
        )
        tool_msgs4 = [m.content for m in conn4.dialogue.dialogue if m.role == "tool"]
        assert tool_msgs4 and "LANGUAGE REMINDER" not in tool_msgs4[-1]

    asyncio.run(_run())


def test_cjk_backflow_layer2_intercept_and_zero_latency_paths():
    """Layer 2a/2b：英文 depth>0 输出纯英文不触发翻译；仍含中文则拦截并走 0-tools 翻译兜底且重预热；中文/en depth=0 不缓冲。"""

    class _SpyLLM:
        def __init__(self, func_reply, trans_reply=None):
            self.func_reply = func_reply
            self.trans_reply = trans_reply
            self.func_calls = []
            self.trans_calls = []

        def response_with_functions(self, session_id, messages, functions=None, **kw):
            self.func_calls.append((list(messages), functions))
            if callable(self.func_reply):
                yield from self.func_reply()
            else:
                yield (self.func_reply, None)

        def response(self, session_id, messages, **kw):
            self.trans_calls.append((list(messages), kw))
            if isinstance(self.trans_reply, Exception):
                raise self.trans_reply
            yield self.trans_reply or ""

    zh_tool_json = json.dumps(
        {"ok": True, "say": "螺母 M4当前库存146包，共2个批次，位于F1-02。注意，库存偏低，低于安全库存150包，缺4包。"},
        ensure_ascii=False,
    )
    real_zh_leak = "螺母 M4 当前库存 146 包，共 2 个批次，位于 F1-02。"
    clean_en_translation = "M4 nuts have 146 packs in stock across 2 batches at F1-02."

    async def _run():
        # Layer 2a: depth>0 首轮直接产出纯英文 -> 推 TTS，0 次翻译调用
        conn_a = _make_conn(asr_language="zh")
        conn_a.loop = asyncio.get_running_loop()
        conn_a.intent_type = "function_call"
        conn_a.func_handler = SimpleNamespace(
            get_functions=lambda: [{"type": "function", "function": {"name": "query_stock", "parameters": {}}}]
        )
        conn_a.llm = _SpyLLM(func_reply=clean_en_translation, trans_reply="SHOULD_NOT_CALL")
        await handleHelloMessage(conn_a, {"type": "hello", "language": "en"})
        conn_a._handle_function_result(
            [(ActionResponse(action=Action.REQLLM, result=zh_tool_json), {"id": "tc_a", "name": "query_stock", "arguments": '{}'})],
            depth=0,
            current_sentence_id="sid-l2a",
        )
        assert _drain_spoken_texts(conn_a.tts) == [clean_en_translation]
        assert len(conn_a.llm.trans_calls) == 0

        # Layer 2b: depth>0 照抄实测中文原句 -> 绝不进 TTS，触发 0-tools 翻译并仅将纯英文送 TTS & dialogue，且调度 post_translate 预热
        conn_b = _make_conn(asr_language="zh")
        conn_b.loop = asyncio.get_running_loop()
        conn_b.intent_type = "function_call"
        conn_b.func_handler = SimpleNamespace(
            get_functions=lambda: [{"type": "function", "function": {"name": "query_stock", "parameters": {}}}]
        )
        conn_b.llm = _SpyLLM(func_reply=real_zh_leak, trans_reply=clean_en_translation)
        warmup_reasons = []
        conn_b._schedule_llm_prefix_warmup = lambda reason: warmup_reasons.append(reason)
        await handleHelloMessage(conn_b, {"type": "hello", "language": "en"})
        conn_b._handle_function_result(
            [(ActionResponse(action=Action.REQLLM, result=zh_tool_json), {"id": "tc_b", "name": "query_stock", "arguments": '{}'})],
            depth=0,
            current_sentence_id="sid-l2b",
        )
        spoken_b = _drain_spoken_texts(conn_b.tts)
        assert spoken_b == [clean_en_translation]
        assert not any(re.search(r"[\u4e00-\u9fff]", t) for t in spoken_b)
        assert len(conn_b.llm.trans_calls) == 1
        trans_msgs, trans_kw = conn_b.llm.trans_calls[0]
        assert len(trans_msgs) == 2 and trans_msgs[0]["role"] == "system" and trans_msgs[1]["content"] == real_zh_leak
        assert "functions" not in trans_kw
        assistant_msgs = [m.content for m in conn_b.dialogue.dialogue if m.role == "assistant" and m.content]
        assert assistant_msgs[-1] == clean_en_translation
        assert "post_translate" in warmup_reasons

        # Layer 2b (direct_answer 变体): depth>0 direct_answer 夹带中文同样拦截翻译，不泄漏
        da_tc = SimpleNamespace(
            index=0,
            id="da_cjk_1",
            function=SimpleNamespace(
                name="direct_answer",
                arguments=json.dumps({"response": real_zh_leak}, ensure_ascii=False),
            ),
        )
        conn_da = _make_conn(asr_language="zh")
        conn_da.loop = asyncio.get_running_loop()
        conn_da.intent_type = "function_call"
        conn_da.func_handler = SimpleNamespace(
            get_functions=lambda: [{"type": "function", "function": {"name": "query_stock", "parameters": {}}}]
        )
        conn_da.llm = _SpyLLM(func_reply=lambda: iter([("", [da_tc])]), trans_reply=clean_en_translation)
        await handleHelloMessage(conn_da, {"type": "hello", "language": "en"})
        conn_da._handle_function_result(
            [(ActionResponse(action=Action.REQLLM, result=zh_tool_json), {"id": "tc_da", "name": "query_stock", "arguments": '{}'})],
            depth=0,
            current_sentence_id="sid-l2da",
        )
        spoken_da = _drain_spoken_texts(conn_da.tts)
        assert spoken_da == [clean_en_translation]
        assert len(conn_da.llm.trans_calls) == 1

        # 翻译异常不崩溃（降级保留原文本，打告警）
        conn_err = _make_conn(asr_language="zh")
        conn_err.loop = asyncio.get_running_loop()
        conn_err.intent_type = "function_call"
        conn_err.func_handler = SimpleNamespace(
            get_functions=lambda: [{"type": "function", "function": {"name": "query_stock", "parameters": {}}}]
        )
        conn_err.llm = _SpyLLM(func_reply=real_zh_leak, trans_reply=RuntimeError("llm down"))
        await handleHelloMessage(conn_err, {"type": "hello", "language": "en"})
        conn_err._handle_function_result(
            [(ActionResponse(action=Action.REQLLM, result=zh_tool_json), {"id": "tc_err", "name": "query_stock", "arguments": '{}'})],
            depth=0,
            current_sentence_id="sid-l2err",
        )
        assert _drain_spoken_texts(conn_err.tts) == [real_zh_leak]

        # 普通中文会话 depth>0 与普通英文 depth==0 均不受缓冲影响（首块流式直推，0 延迟）
        for lang, first_chunk, depth in (("zh", "好的，", 1), ("en", "Sure, ", 0)):
            conn_fast = _make_conn(asr_language="zh")
            conn_fast.loop = asyncio.get_running_loop()
            conn_fast.intent_type = "function_call"
            conn_fast.func_handler = SimpleNamespace(
                get_functions=lambda: [{"type": "function", "function": {"name": "query_stock", "parameters": {}}}]
            )
            await handleHelloMessage(conn_fast, {"type": "hello", "language": lang})
            conn_fast._turn_cjk_tool_result = True
            seen_qsize = []

            def _gen():
                yield (first_chunk, None)
                items = list(conn_fast.tts.tts_text_queue.queue)
                seen_qsize.append(
                    any(m.content_type == ContentType.TEXT and m.content_detail == first_chunk for m in items)
                )
                yield ("rest.", None)

            conn_fast.llm = _SpyLLM(func_reply=_gen)
            conn_fast.chat(None if depth > 0 else "Hello", depth=depth, current_sentence_id=f"sid-fast-{lang}")
            assert seen_qsize == [True], f"expected 0-latency streaming for lang={lang} depth={depth}, got {seen_qsize}"
            assert len(conn_fast.llm.trans_calls) == 0

    asyncio.run(_run())


def test_configurable_write_guard_and_generic_english_base_prompt():
    """轻量化收口：WriteGuard 可通过配置扩展非仓管写动词/工具名，且仓库内置 agent-base-prompt.txt 具备通用英文分支。"""
    from config.local_overrides import LOCAL_AUTHORITATIVE_KEYS, apply_local_overrides
    from core.utils.prompt_manager import PromptManager

    # 1) 白名单支持扩展键
    assert "write_intent_extra_verbs" in LOCAL_AUTHORITATIVE_KEYS
    assert "write_tool_extra_patterns" in LOCAL_AUTHORITATIVE_KEYS
    merged = apply_local_overrides(
        {},
        {
            "write_intent_extra_verbs": ["关掉", "打开"],
            "write_tool_extra_patterns": ["toggle_device"],
        },
    )
    assert merged["write_intent_extra_verbs"] == ["关掉", "打开"]
    assert merged["write_tool_extra_patterns"] == ["toggle_device"]

    # 2) 默认 WriteGuard 行为不变（未配置时不把“关掉”当写操作）
    wg_default = WriteGuard()
    assert wg_default.is_write_intent("出库两个M4") is True
    assert wg_default.is_write_intent("帮我把客厅灯关掉") is False
    assert WriteGuard.is_write_intent("出库两个M4") is True
    assert WriteGuard.is_write_tool("query_lamp_switch") is False

    # 3) 配置 write_intent_extra_verbs / write_tool_extra_patterns 后零改代码触发 WriteGuard
    conn = _make_conn(
        asr_language="zh",
        extra_config={
            "write_intent_extra_verbs": ["关掉", "打开"],
            "write_tool_extra_patterns": ["toggle_device", "query_lamp_switch"],
        },
    )
    conn._write_guard = None  # 强制从 conn.config 重建
    wg = conn._get_write_guard()
    assert wg.is_write_intent("帮我把客厅灯关掉") is True
    assert wg.is_write_intent("打开卧室空调") is True
    assert wg.is_write_intent("出库两个M4") is True  # 默认仓管动词仍保留
    assert wg.is_write_intent("客厅现在多少度") is False
    assert wg.is_write_tool("toggle_device") is True
    assert wg.is_write_tool("query_lamp_switch") is True
    assert wg.is_write_tool("query_temperature") is False

    # 验证 should_arm 在 depth==0 对“帮我把客厅灯关掉”武装
    assert wg.should_arm(
        0,
        "帮我把客厅灯关掉",
        [{"type": "function", "function": {"name": "hass_set_state"}}],
    ) is True

    # 4) 仓库内置 agent-base-prompt.txt 英文分支通用且零中文/零仓管硬编码工具名
    tpl_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "agent-base-prompt.txt",
    )
    with open(tpl_path, "r", encoding="utf-8") as f:
        tpl_content = f.read()
    assert '{%- if language == "English" or language == "en" or language == "en-US" or language == "english" -%}' in tpl_content
    assert "{%- else -%}" in tpl_content and "{%- endif -%}" in tpl_content

    class _MemCache:
        def __init__(self):
            self.d = {}

        def get(self, ct, k):
            return self.d.get((ct, k))

        def set(self, ct, k, v):
            self.d[(ct, k)] = v

    pm = PromptManager.__new__(PromptManager)
    pm.config = {"selected_module": {"TTS": "OVS"}, "TTS": {"OVS": {"language": "中文"}}}
    pm.logger = setup_logging()
    pm.base_prompt_template = tpl_content
    pm.cache_manager = _MemCache()
    pm.CacheType = SimpleNamespace(
        DEVICE_PROMPT="device_prompt", LOCATION="location", WEATHER="weather"
    )
    pm.context_data = ""

    en_rendered = pm.build_enhanced_prompt(
        "You are a concise smart-home voice assistant.",
        "dev-tpl-check",
        language_override="en",
    )
    for tag in (
        "<identity>",
        "<core_rules>",
        "<output_language_directive>",
        "<anti_ai_smell>",
        "<tts_format_constraints>",
        "<tool_and_knowledge>",
        "<speaker_recognition>",
        "<context>",
        "<memory>",
    ):
        assert tag in en_rendered, f"missing {tag} in English template"
    assert "You are a concise smart-home voice assistant." in en_rendered
    assert "query_stock" not in en_rendered and "stock_out" not in en_rendered
    en_before_ctx = en_rendered.split("<context>", 1)[0]
    assert not re.search(r"[\u4e00-\u9fff]", en_before_ctx), "English branch must contain zero Chinese chars"

    zh_rendered = pm.build_enhanced_prompt(
        "你是智能语音助手。",
        "dev-tpl-check",
        language_override="zh",
    )
    assert "你是智能语音助手。" in zh_rendered
    assert "play_music" in zh_rendered  # 原有 else 分支完整保留


if __name__ == "__main__":
    test_fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in test_fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(test_fns)} PASSED")
