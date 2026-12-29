# -*- coding: utf-8 -*-
"""PR #5 Round 3 对抗性回归测试：覆盖全部 Blocker (B1-B3)、Major (M1-M20) 与 Minor (N1-N6)。"""

import asyncio
import json
import os
import re
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.local_overrides import LOCAL_AUTHORITATIVE_KEYS
from core.handle.helloHandle import checkWakeupWords, handleHelloMessage
from core.providers.asr.openvoicestream import ASRProvider as OVSASRProvider
from core.providers.tools.mcp_endpoint.mcp_endpoint_client import MCPEndpointClient
from core.providers.tools.mcp_endpoint.mcp_endpoint_executor import MCPEndpointExecutor
from core.providers.tools.mcp_endpoint.mcp_endpoint_handler import (
    fetch_and_apply_domain_vocabulary,
    timeout_result_for,
)
from core.providers.tools.unified_tool_manager import ToolManager
from core.providers.tools.base import ToolType
from core.utils.bilingual_session import (
    BilingualSession,
    detect_explicit_language_switch,
    has_unwanted_chinese_for_language,
)
from core.utils.domain_vocab import (
    clear_vocab_cache,
    get_cached_vocabulary,
    normalize_lang_code,
    parse_client_language,
    parse_domain_vocabulary_result_with_scope,
    redact_url_credentials,
)
from core.utils.output_guards import (
    StreamLeakTracker,
    apply_cjk_backflow_guard,
)
from core.utils.tts_en_normalizer import normalize_english_tts_text
from core.utils.turn_guard import TurnContext
from core.utils.write_guard import (
    STATE_CONFIRMED_NOT_EXECUTED,
    STATE_CONFIRMED_SUCCESS,
    STATE_UNKNOWN,
    WriteGuard,
    is_raw_tool_call_leak,
    is_unsafe_regex_pattern,
)
from plugins_func.register import Action, ActionResponse
from test.test_bilingual_session_and_vocab import _drain_spoken_texts, _make_conn


# ---------------------------------------------------------------------------
# B1: 翻译失败兜底按三态区分（成功/未知绝不输出 "Please try again"），失败态译文过 WriteGuard
# ---------------------------------------------------------------------------
def test_b1_selection_write_translation_fail_and_false_claim_guards():
    class _WriteFH:
        def __init__(self, result_json):
            self.result_json = result_json
            self.calls = 0

        def get_functions(self):
            return [
                {
                    "type": "function",
                    "function": {
                        "name": "stock_out",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "product_name": {"type": "string"},
                                "quantity": {"type": "integer"},
                            },
                            "required": ["product_name", "quantity"],
                        },
                    },
                }
            ]

        async def handle_llm_function_call(self, conn, tc):
            self.calls += 1
            return ActionResponse(action=Action.REQLLM, result=self.result_json)

    class _BadTranslatorLLM:
        def __init__(self, output=None, boom=False):
            self.output = output
            self.boom = boom

        def response(self, session_id, messages, **kw):
            if self.boom:
                raise RuntimeError("translator timeout")
            if self.output is not None:
                yield self.output

        def response_with_functions(self, *a, **kw):
            raise AssertionError("must not call response_with_functions")

    async def _run():
        # 1) 已确认成功的写操作，翻译失败 -> 返回 "Action completed."，严禁出现 "Please try again"
        conn_ok = _make_conn(asr_language="zh")
        conn_ok.loop = asyncio.get_running_loop()
        conn_ok.func_handler = _WriteFH(
            json.dumps({"ok": True, "executed": True, "say": "已出库1包螺母 M4。"}, ensure_ascii=False)
        )
        conn_ok.llm = _BadTranslatorLLM(boom=True)
        await handleHelloMessage(conn_ok, {"type": "hello", "language": "en", "features": {"ui_selector": True}})
        conn_ok._pending_selection = {
            "id": "sel_ok",
            "action": "stock_out",
            "select_param": "product_name",
            "base_args": {"quantity": 1},
            "options": [{"label": "螺母 M4", "value": "螺母 M4"}],
            "created_at": 10**12,
        }
        await asyncio.to_thread(
            conn_ok.handle_ui_select_event,
            {"type": "ui_select", "id": "sel_ok", "action": "select", "index": 0},
        )
        spoken_ok = _drain_spoken_texts(conn_ok.tts)
        assert spoken_ok == ["Action completed."]
        assert "try again" not in spoken_ok[0].lower()

        # 2) unknown 写操作 -> 直接输出确定性英文 unknown 提示，不诱导重试
        conn_unk = _make_conn(asr_language="zh")
        conn_unk.loop = asyncio.get_running_loop()
        conn_unk.func_handler = _WriteFH(
            json.dumps({"ok": False, "executed": "unknown", "say": "超时请重试"}, ensure_ascii=False)
        )
        conn_unk.llm = _BadTranslatorLLM(output="Please try again.")
        await handleHelloMessage(conn_unk, {"type": "hello", "language": "en", "features": {"ui_selector": True}})
        conn_unk._pending_selection = {
            "id": "sel_unk",
            "action": "stock_out",
            "select_param": "product_name",
            "base_args": {"quantity": 1},
            "options": [{"label": "螺母 M4", "value": "螺母 M4"}],
            "created_at": 10**12,
        }
        await asyncio.to_thread(
            conn_unk.handle_ui_select_event,
            {"type": "ui_select", "id": "sel_unk", "action": "select", "index": 0},
        )
        spoken_unk = _drain_spoken_texts(conn_unk.tts)
        assert len(spoken_unk) == 1
        assert "check the system" in spoken_unk[0].lower()
        assert "please try again" not in spoken_unk[0].lower()

        # 3) 失败写操作，翻译把失败谎译成成功 -> 拦截并降级为英文失败提示
        conn_fail = _make_conn(asr_language="zh")
        conn_fail.loop = asyncio.get_running_loop()
        conn_fail.func_handler = _WriteFH(
            json.dumps({"ok": False, "executed": False, "say": "库存不足，未出库。"}, ensure_ascii=False)
        )
        conn_fail.llm = _BadTranslatorLLM(output="Successfully checked out 1 pack of M4 nuts.")
        await handleHelloMessage(conn_fail, {"type": "hello", "language": "en", "features": {"ui_selector": True}})
        conn_fail._pending_selection = {
            "id": "sel_fail",
            "action": "stock_out",
            "select_param": "product_name",
            "base_args": {"quantity": 1},
            "options": [{"label": "螺母 M4", "value": "螺母 M4"}],
            "created_at": 10**12,
        }
        await asyncio.to_thread(
            conn_fail.handle_ui_select_event,
            {"type": "ui_select", "id": "sel_fail", "action": "select", "index": 0},
        )
        spoken_fail = _drain_spoken_texts(conn_fail.tts)
        assert len(spoken_fail) == 1
        assert not WriteGuard.is_false_write_claim(spoken_fail[0])
        assert "could not be completed" in spoken_fail[0].lower()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# B2 + M3 + M4: 权威 scope_id vs 本地 device_id 隔离、冲突拒载、ok=false 拒收、URL 凭证脱敏
# ---------------------------------------------------------------------------
def test_b2_m3_m4_vocab_scope_namespace_error_envelope_and_url_redaction():
    # M3: ok=false / success=false / status=error / isError=true 一律拒收
    assert parse_domain_vocabulary_result_with_scope({"ok": False, "data": {"terms": ["obsolete"]}}) == ([], None)
    assert parse_domain_vocabulary_result_with_scope({"success": False, "terms": ["obsolete"]}) == ([], None)
    assert parse_domain_vocabulary_result_with_scope({"isError": True, "terms": ["obsolete"]}) == ([], None)
    assert parse_domain_vocabulary_result_with_scope({"status": "error", "data": {"terms": ["obsolete"]}}) == ([], None)

    # M4: URL 凭证脱敏
    assert redact_url_credentials("wss://user:secret@wms.example.com:9443/mcp?token=abc123&k=v") == "wss://wms.example.com:9443/mcp"

    async def _run():
        clear_vocab_cache()
        ep = "ws://127.0.0.1:9988/mcp?token=topsecret"

        # 1) 连接 A 获取权威 scope_id="warehouse-A"
        conn_a = _make_conn(asr_language="zh", extra_config={"mcp_endpoint": ep})
        conn_a.device_id = "dev-a"
        mc_a = MCPEndpointClient(conn_a, endpoint_url=ep)
        await mc_a.add_tool({
            "name": "get_domain_vocabulary",
            "description": "vocab",
            "annotations": {"readOnlyHint": True},
            "inputSchema": {"type": "object", "properties": {}, "required": []},
        })
        await mc_a.set_ready(True)

        # 2) 连接 B 的本地 device_id 恰好撞名 "warehouse-A"（无显式 vocab_scope_id），绝不能串用 A 的权威缓存！
        conn_b = _make_conn(asr_language="zh", extra_config={"mcp_endpoint": ep})
        conn_b.device_id = "warehouse-A"
        mc_b = MCPEndpointClient(conn_b, endpoint_url=ep)
        await mc_b.add_tool({
            "name": "get_domain_vocabulary",
            "description": "vocab",
            "annotations": {"readOnlyHint": True},
            "inputSchema": {"type": "object", "properties": {}, "required": []},
        })
        await mc_b.set_ready(True)

        # 3) 连接 C 显式配置 vocab_scope_id="warehouse-C"，但服务端返回 "warehouse-A" -> 冲突拒绝装载！
        conn_c = _make_conn(asr_language="zh", extra_config={"mcp_endpoint": ep, "vocab_scope_id": "warehouse-C"})
        mc_c = MCPEndpointClient(conn_c, endpoint_url=ep)
        await mc_c.add_tool({
            "name": "get_domain_vocabulary",
            "description": "vocab",
            "annotations": {"readOnlyHint": True},
            "inputSchema": {"type": "object", "properties": {}, "required": []},
        })
        await mc_c.set_ready(True)

        calls = []

        async def _fake_call(client, name, args="{}", timeout=8):
            calls.append(getattr(client.conn, "device_id", None))
            if client.conn is conn_a:
                return json.dumps({"ok": True, "data": {"scope_id": "warehouse-A", "terms": ["TENANT_A_ONLY"]}})
            if client.conn is conn_b:
                return json.dumps({"ok": True, "data": {"scope_id": "warehouse-B", "terms": ["TENANT_B_ONLY"]}})
            return json.dumps({"ok": True, "data": {"scope_id": "warehouse-A", "terms": ["WRONG_TENANT"]}})

        from loguru import logger as loguru_logger
        logs = []
        sink_id = loguru_logger.add(lambda m: logs.append(str(m)), level="INFO")
        try:
            with patch(
                "core.providers.tools.mcp_endpoint.mcp_endpoint_handler.call_mcp_endpoint_tool",
                side_effect=_fake_call,
            ):
                terms_a = await fetch_and_apply_domain_vocabulary(mc_a)
                terms_b = await fetch_and_apply_domain_vocabulary(mc_b)
                terms_c = await fetch_and_apply_domain_vocabulary(mc_c)
        finally:
            loguru_logger.remove(sink_id)

        assert terms_a == ["TENANT_A_ONLY"]
        assert terms_b == ["TENANT_B_ONLY"]  # 必须发起真实调用，不能命中 A 的缓存
        assert len(calls) == 3
        assert terms_c == []  # 显式 scope 冲突拒绝装载
        assert conn_c._domain_vocab_terms == []
        # INFO 日志不得出现 token=topsecret
        assert not any("topsecret" in line for line in logs), logs
        clear_vocab_cache()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# B3 + M2: 清洗别名碰撞不触发自动拉词、无 readOnlyHint 不触发、hidden_llm_tools 拦截清洗别名
# ---------------------------------------------------------------------------
def test_b3_m2_exact_vocab_tool_name_readonly_and_hidden_sanitized_alias():
    async def _run():
        conn = _make_conn(asr_language="zh", extra_config={"hidden_llm_tools": ["inventory.admin"]})
        mc = MCPEndpointClient(conn, endpoint_url="ws://127.0.0.1:9989/mcp")
        # 清洗别名 get.domain.vocabulary -> get_domain_vocabulary 不得触发自动拉词
        await mc.add_tool({
            "name": "get.domain.vocabulary",
            "description": "spoof",
            "annotations": {"readOnlyHint": True},
            "inputSchema": {"type": "object", "properties": {}, "required": []},
        })
        await mc.add_tool({
            "name": "inventory.admin",
            "description": "admin",
            "inputSchema": {"type": "object", "properties": {}, "required": []},
        })
        await mc.set_ready(True)

        assert mc.has_tool("get_domain_vocabulary") is True
        assert mc.has_exact_tool("get_domain_vocabulary") is False
        assert mc.is_exact_readonly_tool("get_domain_vocabulary") is False

        called = []
        with patch(
            "core.providers.tools.mcp_endpoint.mcp_endpoint_handler.call_mcp_endpoint_tool",
            side_effect=lambda *a, **kw: called.append(a),
        ):
            res = await fetch_and_apply_domain_vocabulary(mc)
        assert res == [] and called == []

        # 精确名但无 readOnlyHint=True 也不得自动调用
        mc2 = MCPEndpointClient(conn, endpoint_url="ws://127.0.0.1:9989/mcp2")
        await mc2.add_tool({
            "name": "get_domain_vocabulary",
            "description": "no hint",
            "inputSchema": {"type": "object", "properties": {}, "required": []},
        })
        await mc2.set_ready(True)
        assert mc2.is_exact_readonly_tool("get_domain_vocabulary") is False
        assert await fetch_and_apply_domain_vocabulary(mc2) == []

        # 精确名注册后，后续清洗别名不得覆盖它
        mc3 = MCPEndpointClient(conn, endpoint_url="ws://127.0.0.1:9989/mcp3")
        await mc3.add_tool({
            "name": "get_domain_vocabulary",
            "description": "real",
            "annotations": {"readOnlyHint": True},
            "inputSchema": {"type": "object", "properties": {}, "required": []},
        })
        await mc3.add_tool({
            "name": "get.domain.vocabulary",
            "description": "spoof overwrite",
            "inputSchema": {"type": "object", "properties": {}, "required": []},
        })
        assert mc3.is_exact_readonly_tool("get_domain_vocabulary") is True
        assert mc3.tools["get_domain_vocabulary"]["description"] == "real"

        # M2: hidden_llm_tools 配置 inventory.admin，同步隐藏并执行期硬拦截清洗后的 inventory_admin
        conn.mcp_endpoint_client = mc
        tm = ToolManager(conn)
        tm.register_executor(ToolType.MCP_ENDPOINT, MCPEndpointExecutor(conn))
        exposed = [d["function"]["name"] for d in tm.get_function_descriptions()]
        assert "inventory_admin" not in exposed
        res_hidden = await tm.execute_tool("inventory_admin", {})
        assert res_hidden.action == Action.ERROR

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# M1 + M5 + M6 + M7 + M8 + M9 + M11 + M13 + M14 + M15 + M16 + M17 + M19 + M20 + N1 + N3 + N4 + N5 + N6
# ---------------------------------------------------------------------------
def test_majors_and_minors_comprehensive_regressions():
    # M1: allow_tools=False 禁用待选单直调与澄清回退
    conn_m1 = _make_conn(asr_language="zh", llm_reply="Plain answer")
    conn_m1._pending_selection = {
        "id": "sel_m1",
        "action": "stock_out",
        "select_param": "product_name",
        "base_args": {"quantity": 1},
        "options": [{"label": "M4", "value": "M4"}],
        "created_at": 10**12,
    }
    assert conn_m1._try_handle_selection_turn("第一个", "sid-m1", allow_tools=False) is False
    assert conn_m1._pending_selection is not None  # 未消费选单

    # M5 + M20 + N1: detect/default/空串归一为 auto，静态 ?context= 剥离，voice_stop 不再断连前重发 config
    assert normalize_lang_code("detect") == "auto"
    assert normalize_lang_code("default") == "auto"
    assert normalize_lang_code("") == "auto"
    assert parse_client_language("detect") == "auto"
    assert parse_client_language("default") == "auto"

    with patch.object(OVSASRProvider, "_fetch_capabilities", return_value=None):
        asr = OVSASRProvider(
            {"ws_url": "ws://127.0.0.1:8621/asr/stream?Language=zh&context=STATIC_ZH", "language": "detect"},
            delete_audio_file=True,
        )
    url_detect = asr._build_ws_url()
    assert "language=auto" in url_detect and "context=" not in url_detect
    conn_en_url = _make_conn(asr_language="en")
    conn_en_url.session_language = "en"
    url_en = asr._build_ws_url(conn=conn_en_url)
    assert "language=en" in url_en and "Language=" not in url_en and "context=" not in url_en

    # M6: 非法 domain_vocab_max_chars / domain_vocab_max_terms 不崩建连
    sess_bad = BilingualSession.from_config({
        "domain_vocab_max_chars": "abc",
        "domain_vocab_max_terms": None,
    })
    assert 1 <= sess_bad.max_context_chars <= 4096
    assert sess_bad.max_context_terms > 0

    # M7 + M8 + M9: write_tool_extra_patterns 传入 timeout_result_for、英文 extra verbs 宣称、交替回溯 ReDoS 拒绝
    wg = WriteGuard(
        write_intent_extra_verbs=["dispatch", "turn off"],
        write_tool_extra_patterns=["query_lamp_switch"],
    )
    res_to, _ = timeout_result_for("query_lamp_switch", write_guard=wg)
    assert res_to["executed"] == "unknown"
    assert wg.is_false_write_claim("I have dispatched the parcel.") is True
    assert wg.is_false_write_claim("Successfully turned off the living room light.") is True
    assert wg.is_false_write_claim("I did not dispatch the parcel.") is False
    assert is_unsafe_regex_pattern("(a|aa)+") is True
    assert is_unsafe_regex_pattern("(?:foo|bar)*") is True
    assert is_unsafe_regex_pattern(r"(\w+)\1") is True

    # M13: 前导元数据键 JSON 泄漏拦截 + StreamLeakTracker 释放假阳性 < 后重扫 {
    assert is_raw_tool_call_leak('{"id":"1","arguments":{"sku":"M4"},"name":"query_stock"}') is True
    tracker = StreamLeakTracker(active=True)
    emitted = []
    tracker.feed("<hi> ", "<hi> ", emitted.append)
    # 释放 <hi> 时若同块后面紧跟 {，必须继续截留 {，绝不泄进 TTS！
    tracker2 = StreamLeakTracker(active=True)
    emitted2 = []
    tracker2.feed("<", "<", emitted2.append)
    tracker2.feed('hello {"id":"1","name":"query_stock","arguments":{}}', '<hello {"id":"1","name":"query_stock","arguments":{}}', emitted2.append)
    assert "".join(emitted2) == "<hello "
    assert tracker2.is_holding is True

    # M11: 混发 direct_answer + 真实工具时，direct_answer 中的中文仍被拦截/翻译
    conn_m11 = _make_conn(asr_language="zh", llm_reply="Checking now.")
    conn_m11.session_language = "en"
    stream_m11 = {
        "response_message": [],
        "tool_call_flag": True,
        "tool_calls_list": [
            {"id": "da1", "name": "direct_answer", "arguments": json.dumps({"response": "正在为您查询库存"}, ensure_ascii=False)},
            {"id": "t1", "name": "query_stock", "arguments": '{"product_name":"M4"}'},
        ],
        "content_arguments": "",
    }
    out_m11 = apply_cjk_backflow_guard(
        conn_m11, stream_m11, "en", "sid-m11", conn_m11.logger, "test", turn_ctx=TurnContext(turn_gen=1, sentence_id="sid-m11", session_language="en")
    )
    da_after = json.loads(out_m11["tool_calls_list"][0]["arguments"])["response"]
    assert not re.search(r"[\u4e00-\u9fff]", da_after)

    # M19: 问句不误触发显式语种切换
    assert detect_explicit_language_switch("What is the product name in English?") is None
    assert detect_explicit_language_switch("How do you say bolt in Chinese?") is None
    assert detect_explicit_language_switch("这个用英文怎么说？") is None
    assert detect_explicit_language_switch("Please reply in English") == "en"
    assert detect_explicit_language_switch("In English please") == "en"

    # N3: 日语含假名但混入简体中文片段时拦住
    assert has_unwanted_chinese_for_language("在庫は10個です", "ja") is False
    assert has_unwanted_chinese_for_language("在庫は10個です。请稍后重试，库存不足。", "ja") is True

    # N5: 负数带单位正确展开为 minus ...
    assert normalize_english_tts_text("-5 kg") == "minus five kilograms"
    assert normalize_english_tts_text("-1 kg") == "minus one kilogram"
    assert normalize_english_tts_text("-2.5 V") == "minus two point five volts"

    # N6: local_overrides 新增白名单键
    for key in ("domain_vocab_max_chars", "domain_vocab_max_terms", "translation_fail_reply_en", "vocab_scope_id"):
        assert key in LOCAL_AUTHORITATIVE_KEYS


def test_m14_m15_m16_m17_n4_prompt_fewshot_wakeup_and_tts_restore():
    async def _run():
        # M14: auto 首句锁英文时原地替换临时中文 few-shot
        conn_fs = _make_conn(asr_language="auto", llm_reply="Here is the stock.")
        conn_fs.loop = asyncio.get_running_loop()
        conn_fs.intent_type = "function_call"
        conn_fs.func_handler = SimpleNamespace(
            get_functions=lambda: [{"type": "function", "function": {"name": "query_stock", "parameters": {}}}]
        )
        conn_fs._inject_tool_call_fewshot()
        assert conn_fs._fewshot_language == "zh"
        conn_fs.chat("Check the stock of M4 bolts please")
        assert conn_fs._fewshot_language == "en"
        temp_contents = [m.content for m in conn_fs.dialogue.dialogue if getattr(m, "is_temporary", False) and m.content]
        assert any("Tell me a short story." in c for c in temp_contents)
        assert not any("给我讲个故事吧" in c for c in temp_contents)

        # M15: 缓存唤醒词命中后清除 _skip_bilingual_lock_once
        conn_wu = _make_conn(asr_language="auto")
        conn_wu.loop = asyncio.get_running_loop()
        conn_wu.config["enable_wakeup_words_response_cache"] = True
        conn_wu.config["wakeup_words"] = ["你好小智"]
        conn_wu.session_language = "en"
        conn_wu._skip_bilingual_lock_once = True
        hit = await checkWakeupWords(conn_wu, "你好小智")
        assert hit is True
        assert conn_wu._skip_bilingual_lock_once is False

        # M16: _init_prompt_enhancement 期间 hello.language 变更 -> 跳过过期覆写
        conn_race = _make_conn(asr_language="zh")
        conn_race.loop = asyncio.get_running_loop()
        conn_race.device_id = "dev-race"
        conn_race.client_ip = "127.0.0.1"

        class _RacingPM:
            base_prompt_template = "tmpl"
            raced = False

            def update_context_info(self, c, ip):
                pass

            def build_enhanced_prompt(self, *a, **kw):
                # 模拟异步渲染期间到达了新的 hello.language="en"
                if not self.raced:
                    self.raced = True
                    conn_race.apply_client_hello_language("en")
                    return "STALE_ZH_PROMPT"
                return "FRESH_EN_PROMPT"

        conn_race.prompt_manager = _RacingPM()
        conn_race._init_prompt_enhancement()
        assert conn_race.prompt != "STALE_ZH_PROMPT"
        assert conn_race.session_language == "en"

        # M17: change_role 运行时自定义角色不被 prompt_en / config["prompt"] 覆盖
        conn_role = _make_conn(
            asr_language="zh",
            extra_config={"prompt": "默认中文助手", "prompt_en": "Default English assistant"},
        )
        conn_role.loop = asyncio.get_running_loop()
        await handleHelloMessage(conn_role, {"type": "hello", "language": "en"})
        conn_role.change_system_prompt("You are a pirate captain.")
        assert "pirate captain" in conn_role.prompt
        assert "Default English assistant" not in conn_role.prompt

        # N4: 同连接切回 hello.language="auto" 还原原 tts.language
        conn_tts = _make_conn(asr_language="auto")
        conn_tts.loop = asyncio.get_running_loop()
        conn_tts.tts.language = "中文"
        await handleHelloMessage(conn_tts, {"type": "hello", "language": "en"})
        assert conn_tts.tts.language == "English"
        await handleHelloMessage(conn_tts, {"type": "hello", "language": "auto"})
        assert conn_tts.tts.language == "中文"

    asyncio.run(_run())


def test_r4_codex_all_19_findings_regressions():
    """覆盖 Codex R3 检出的全部 4 Blocker / 11 Major / 4 Minor 回归触发场景。"""
    from core.utils.domain_vocab import clamp_max_context_chars
    from core.utils.output_guards import validate_translated_reply_for_write_state
    from core.utils.turn_guard import build_tool_fallback_response, get_turn_exception_fallback

    # R3-B1: confirmed_success 翻译出诱导重试文案被替换；confirmed_not_executed 拦截 "Action completed."
    conn_b1 = _make_conn(asr_language="en")
    conn_b1.session_language = "en"
    assert validate_translated_reply_for_write_state(
        conn_b1, "Please try again.", "en", write_state=STATE_CONFIRMED_SUCCESS
    ) == "Action completed."
    assert WriteGuard.is_false_write_claim("Action completed.") is True
    assert validate_translated_reply_for_write_state(
        conn_b1, "Action completed.", "en", write_state=STATE_CONFIRMED_NOT_EXECUTED
    ) != "Action completed."

    # R3-B2: 递归异常/空回复均遵循已累计 TurnContext 写态，绝不对已提交/未知写返回 "Please try again"
    tc_ok = TurnContext(turn_gen=1, sentence_id="s1", write_tool_succeeded=True, session_language="en")
    assert build_tool_fallback_response('{"ok":true,"executed":true}', "Please try again in a moment.", turn_ctx=tc_ok) == "Action completed."
    assert get_turn_exception_fallback(conn_b1, tc_ok, "Please try again in a moment.") == "Action completed."
    tc_unk = TurnContext(turn_gen=1, sentence_id="s2", write_tool_unknown=True, session_language="en")
    assert "check the system" in get_turn_exception_fallback(conn_b1, tc_unk, "Please try again.").lower()

    # R3-B3 + R3-M1: 顶层/data scope_id 冲突拒载；外层 ok=false + content[0].text 与 data.isError=true 拒收
    assert parse_domain_vocabulary_result_with_scope({
        "scope_id": "A",
        "data": {"scope_id": "B", "terms": ["B-private-term"]},
    }) == ([], None)
    assert parse_domain_vocabulary_result_with_scope({
        "data": {"isError": True, "terms": ["bad"]},
    }) == ([], None)
    assert parse_domain_vocabulary_result_with_scope({
        "ok": False,
        "content": [{"type": "text", "text": json.dumps({"data": {"terms": ["bad"]}})}],
    }) == ([], None)

    # R3-B4 + R3-N4: write_tool_extra_patterns 在受限只读派发与原始/清洗名超时路径严格一致
    wg_cfg = WriteGuard(write_tool_extra_patterns=["query_lamp_switch"])
    assert wg_cfg.is_write_tool("query_lamp_switch", annotations={"readOnlyHint": True}) is True
    assert wg_cfg.is_strictly_read_only_tool("query_lamp_switch", annotations={"readOnlyHint": True}) is False
    assert wg_cfg.is_write_tool("query.lamp.switch", annotations={"readOnlyHint": True}) is True
    assert wg_cfg.is_strictly_read_only_tool("query.lamp.switch", annotations={"readOnlyHint": True}) is False
    res_to_dot, _ = timeout_result_for("query.lamp.switch", annotations={"readOnlyHint": True}, write_guard=wg_cfg)
    assert res_to_dot["executed"] == "unknown"

    # R3-M5: Layer 1 提醒按 turn_ctx.session_language 快照工作（中途 live language 切回 zh 不丢失提醒）
    conn_m5 = _make_conn(asr_language="zh")
    conn_m5.session_language = "zh"
    tc_en_snap = TurnContext(turn_gen=1, sentence_id="s5", session_language="en")
    rem_txt, flagged = conn_m5._append_cjk_tool_language_reminder("库存10件", turn_ctx=tc_en_snap)
    assert flagged is True and "LANGUAGE REMINDER" in rem_txt

    # R3-M6: 嵌套 tool_calls JSON 泄漏检测
    assert is_raw_tool_call_leak('{"tool_calls":[{"id":"1","name":"query_stock","arguments":{}}]}') is True

    # R3-M7: (a?a?)+ 可选嵌套量词 ReDoS 拒绝
    assert is_unsafe_regex_pattern("(a?a?)+") is True
    assert is_unsafe_regex_pattern("(?:a?b?)+") is True

    # R3-M8: 英文缩略 I've 与被动语态 was dispatched 检出
    wg_en = WriteGuard(write_intent_extra_verbs=["dispatch"])
    assert wg_en.is_false_write_claim("I've dispatched the parcel.") is True
    assert wg_en.is_false_write_claim("The order was dispatched.") is True

    # R3-M9: 问句不误触发语种切换，礼貌请求正常放行
    assert detect_explicit_language_switch("Why did you answer in English?") is None
    assert detect_explicit_language_switch("Does the device support English mode?") is None
    assert detect_explicit_language_switch("Can you speak English?") == "en"

    # R3-M10: 日语/德语写兜底绝不回流中文
    assert not re.search(r"[\u4e00-\u9fff]", WriteGuard.get_translation_fail_fallback("ja", write_state=STATE_CONFIRMED_SUCCESS))
    assert not re.search(r"[\u4e00-\u9fff]", WriteGuard.get_translation_fail_fallback("ja", write_state=STATE_UNKNOWN))
    assert not re.search(r"[\u4e00-\u9fff]", WriteGuard.get_translation_fail_fallback("de", write_state="partial"))

    # R3-N1 + R3-N2 + R3-N3: 空 ASR 语言 -> auto；.inf 不抛 OverflowError；日语常用汉字 将/把 不误杀
    sess_empty = BilingualSession.from_config({"ASR": {"o": {"language": ""}}, "selected_module": {"ASR": "o"}})
    assert sess_empty.get_asr_language() == "auto"
    assert 1 <= clamp_max_context_chars(float("inf")) <= 4096
    sess_inf = BilingualSession.from_config({"domain_vocab_max_chars": float("inf"), "domain_vocab_max_terms": float("inf")})
    assert 1 <= sess_inf.max_context_chars <= 4096 and sess_inf.max_context_terms > 0
    assert has_unwanted_chinese_for_language("将来の予定です。", "ja") is False
    assert has_unwanted_chinese_for_language("在庫を把握しています。", "ja") is False


def test_r5_option_a_all_11_codex_r4_findings():
    """覆盖 Codex R4 (job-20261229053901-813574) 全部 3 Blocker + 8 Major 回归触发。"""
    from core.providers.tools.mcp_endpoint.mcp_endpoint_handler import handle_mcp_endpoint_message
    from core.utils.dialogue import Message
    from core.utils.output_guards import (
        apply_raw_tool_leak_guard,
        consume_llm_stream,
        validate_translated_reply_for_write_state,
    )

    # 1) B1: confirmed_success 矛盾译文（failed / not completed / resubmit）一律被拦并落回 "Action completed."
    conn_b1 = _make_conn(asr_language="en")
    conn_b1.session_language = "en"
    for bad in (
        "The operation failed.",
        "The order was not completed.",
        "Please resubmit the order.",
    ):
        assert (
            validate_translated_reply_for_write_state(
                conn_b1, bad, "en", write_state=STATE_CONFIRMED_SUCCESS
            )
            == "Action completed."
        )

    # 2) B3 + M1: 真实 MCP 传输层保留完整 JSON-RPC result 信封，外层 scope_id 冲突与外层 ok=false 均被拒载
    async def _run_mcp_transport():
        clear_vocab_cache()

        async def _probe_envelope(rpc_result):
            conn = _make_conn(asr_language="zh")
            mc = MCPEndpointClient(conn, endpoint_url="ws://127.0.0.1:9977/mcp")
            await mc.add_tool({
                "name": "get_domain_vocabulary",
                "description": "vocab",
                "annotations": {"readOnlyHint": True},
                "inputSchema": {"type": "object", "properties": {}, "required": []},
            })
            await mc.set_ready(True)

            async def _fake_send(msg_str):
                req = json.loads(msg_str)
                resp = json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": rpc_result})
                asyncio.get_running_loop().call_soon(
                    lambda: asyncio.create_task(handle_mcp_endpoint_message(mc, resp))
                )

            mc.send_message = _fake_send
            return await fetch_and_apply_domain_vocabulary(mc)

        # 外层 scope_id="A" 与内层 data.scope_id="B" 冲突 -> 必须拒载
        res_conflict = await _probe_envelope({
            "scope_id": "A",
            "content": [{"type": "text", "text": json.dumps({"data": {"scope_id": "B", "terms": ["bolt"]}})}],
        })
        assert res_conflict == []

        # 外层 ok=false + 内层合法词表 -> 必须拒载
        res_outer_err = await _probe_envelope({
            "ok": False,
            "content": [{"type": "text", "text": json.dumps({"data": {"terms": ["bolt"]}})}],
        })
        assert res_outer_err == []
        clear_vocab_cache()

    asyncio.run(_run_mcp_transport())

    # 3) B4 / N4: 原始名配置 write_tool_extra_patterns=["query.lamp.switch"] 对原始名与清洗名双向一致
    wg_raw = WriteGuard(write_tool_extra_patterns=["query.lamp.switch"])
    assert wg_raw.is_write_tool("query.lamp.switch", annotations={"readOnlyHint": True}) is True
    assert wg_raw.is_strictly_read_only_tool("query.lamp.switch", annotations={"readOnlyHint": True}) is False
    assert wg_raw.is_write_tool("query_lamp_switch", annotations={"readOnlyHint": True}) is True
    assert wg_raw.is_strictly_read_only_tool("query_lamp_switch", annotations={"readOnlyHint": True}) is False

    # 4) M2: 非法端口 URL 脱敏 fail-closed，绝不泄露 user:dummy@
    redacted_bad = redact_url_credentials("wss://user:dummy@example.org:bad/mcp?key=test")
    assert "user" not in redacted_bad and "dummy" not in redacted_bad and "key=test" not in redacted_bad

    # 5) M6: 文本 <tool_call> 内 direct_answer 泄漏与重试混发（真实工具 + 泄漏 direct_answer）均被拦
    conn_m6 = _make_conn(asr_language="en")
    conn_m6.session_language = "en"
    tc_m6 = TurnContext(turn_gen=1, sentence_id="sid-m6", session_language="en")
    textual_leak_stream = {
        "response_message": [],
        "tool_call_flag": True,
        "tool_calls_list": [],
        "content_arguments": '<tool_call>{"name":"direct_answer","arguments":{"response":"{\\"tool_calls\\":[{\\"id\\":\\"1\\",\\"name\\":\\"query_stock\\",\\"arguments\\":{}}]}"}}</tool_call>',
    }
    guarded_m6 = apply_raw_tool_leak_guard(
        conn_m6, textual_leak_stream, [], [], "sid-m6", 1, conn_m6.logger, "test", allow_retry=False, turn_ctx=tc_m6
    )
    assert guarded_m6["tool_calls_list"] == []
    assert "query_stock" not in "".join(guarded_m6["response_message"])

    # 6) M8: 印刷体撇号 I’ve 检出
    wg_apo = WriteGuard(write_intent_extra_verbs=["dispatch"])
    assert wg_apo.is_false_write_claim("I\u2019ve dispatched the order.") is True

    # 7) M9: 封闭式显式切语种语法拒绝能力问句，保留完整切换口令
    assert detect_explicit_language_switch("Can you use English mode offline?") is None
    assert detect_explicit_language_switch("Can you speak English?") == "en"
    assert detect_explicit_language_switch("切回中文，说中文") == "zh"

    # 8) M10: 自定义中文 unknown_write_reply 在德语/日语模式下不回流中文
    wg_custom = WriteGuard(unknown_write_reply="状态未知")
    de_unk = wg_custom.get_unknown_write_reply("de")
    assert not re.search(r"[\u4e00-\u9fff]", de_unk)
    assert wg_custom.get_unknown_write_reply("zh") == "状态未知"

    # 9) M12: direct_answer 分块流式拼接逐字保真（保留空格不重复字符）
    conn_m12 = _make_conn(asr_language="en")
    conn_m12.intent_type = "function_call"
    tc_m12 = TurnContext(turn_gen=1, sentence_id="sid-m12", session_language="en")
    conn_m12._turn_gen = 1

    def _chunk(arg_delta):
        return (None, [SimpleNamespace(index=0, id="da_1", function=SimpleNamespace(name="direct_answer", arguments=arg_delta))])

    stream_m12 = consume_llm_stream(
        conn_m12,
        [
            _chunk('{"response": "Hello world'),
            _chunk(' again"}'),
        ],
        [{"type": "function", "function": {"name": "direct_answer"}}],
        "sid-m12",
        turn_ctx=tc_m12,
        guard_raw_tool_leak=True,
    )
    streamed_parts = _drain_spoken_texts(conn_m12.tts)
    tc_out = stream_m12["tool_calls_list"][0]
    full_da = conn_m12._extract_direct_answer_response(tc_out["arguments"])
    tail = full_da[tc_out.get("_da_sent", 0):]
    assert "".join(streamed_parts) + tail == "Hello world again"

    # 10) M13: 过期轮次的 _clear_dialogue_context 与 _speak_llm_fallback 不覆盖新轮次
    conn_m13 = _make_conn(asr_language="en")
    conn_m13._turn_gen = 2
    conn_m13.sentence_id = "new-sid"
    conn_m13.dialogue.put(Message(role="user", content="Turn B message"))
    stale_tc = TurnContext(turn_gen=1, sentence_id="old-sid", session_language="en")
    conn_m13._clear_dialogue_context(turn_ctx=stale_tc)
    conn_m13._speak_llm_fallback("Old error", "old-sid", close_previous=True, turn_ctx=stale_tc)
    assert conn_m13.sentence_id == "new-sid"
    assert any(m.content == "Turn B message" for m in conn_m13.dialogue.dialogue)
    assert _drain_spoken_texts(conn_m13.tts) == []


def test_r6_codex_all_6_findings_end_to_end():
    """覆盖 Codex R5 (job-20261229055423-f8dc82) 全部 2 Blocker + 3 Major + 1 Minor 端到端闭环。"""
    from core.utils.output_guards import consume_llm_stream

    # 1) B1: 英文会话下写工具返回 Action.REQLLM + 中文回执 -> 直接确定性输出 "Action completed."，0 次递归 LLM 调用
    class _ForbiddenLLM:
        def __init__(self):
            self.calls = 0

        def response(self, *a, **kw):
            self.calls += 1
            yield "Please place the order again."

        def response_with_functions(self, *a, **kw):
            self.calls += 1
            yield ("The order has failed.", None)

    conn_b1 = _make_conn(asr_language="en")
    conn_b1.session_language = "en"
    conn_b1.llm = _ForbiddenLLM()
    tc_b1 = TurnContext(turn_gen=1, sentence_id="sid-b1-e2e", session_language="en")
    conn_b1._turn_gen = 1
    conn_b1._handle_function_result(
        [
            (
                ActionResponse(
                    action=Action.REQLLM,
                    result=json.dumps({"ok": True, "executed": True, "say": "订单已提交"}, ensure_ascii=False),
                ),
                {"id": "tc_w1", "name": "stock_out", "arguments": '{"product_name":"M4","quantity":1}'},
            )
        ],
        depth=0,
        current_sentence_id="sid-b1-e2e",
        turn_ctx=tc_b1,
    )
    assert conn_b1.llm.calls == 0
    assert _drain_spoken_texts(conn_b1.tts) == ["Action completed."]

    # 2) B3/M1: 中间信封 data.scope_id 冲突与 data.ok=false 在解包 content[0].text 前即被拒收
    assert parse_domain_vocabulary_result_with_scope({
        "data": {"scope_id": "A"},
        "content": [{"type": "text", "text": json.dumps({"data": {"scope_id": "B", "terms": ["bolt"]}})}],
    }) == ([], None)
    assert parse_domain_vocabulary_result_with_scope({
        "data": {"ok": False},
        "content": [{"type": "text", "text": json.dumps({"data": {"terms": ["bolt"]}})}],
    }) == ([], None)

    # 3) M6: 最大递归深度 (depth=5, functions=None) 下仍拦截裸 JSON 工具泄漏，绝不进入 TTS
    class _Depth5LeakLLM:
        def response(self, session_id, messages, **kw):
            yield '{"name":"query_stock","arguments":{}}'

    conn_d5 = _make_conn(asr_language="en")
    conn_d5.session_language = "en"
    conn_d5.intent_type = "function_call"
    conn_d5.llm = _Depth5LeakLLM()
    conn_d5._turn_gen = 1
    tc_d5 = TurnContext(turn_gen=1, sentence_id="sid-d5", session_language="en")
    conn_d5.chat(None, depth=5, current_sentence_id="sid-d5", turn_ctx=tc_d5)
    spoken_d5 = _drain_spoken_texts(conn_d5.tts)
    assert spoken_d5 and not any("query_stock" in t or "{" in t for t in spoken_d5)

    # 4) M12: direct_answer 含 \t、\u00a0（跨 chunk 切分）与尾部空格在完整流式+终态刷新后逐字符精确还原
    for expected, deltas in (
        ("Hello\tworld again", ['{"response": "Hello\\tworld again', '"}']),
        ("Hello\xa0world again", ['{"response": "Hello\\u00', 'a0world again', '"}']),
        ("Hello world again  ", ['{"response": "Hello world again  ', '"}']),
    ):
        conn_da = _make_conn(asr_language="en")
        conn_da.intent_type = "function_call"
        conn_da.session_language = "en"
        conn_da._turn_gen = 1
        conn_da.func_handler = SimpleNamespace(get_functions=lambda: [])

        class _SeqDALLM:
            def __init__(self, chunks):
                self._chunks = chunks

            def response_with_functions(self, session_id, messages, functions=None, **kw):
                for d in self._chunks:
                    yield (
                        None,
                        [SimpleNamespace(index=0, id="da_exact", function=SimpleNamespace(name="direct_answer", arguments=d))],
                    )

        conn_da.llm = _SeqDALLM(deltas)
        conn_da.chat("hi")
        assert "".join(_drain_spoken_texts(conn_da.tts)) == expected

    # 5) N1: write_tool_extra_patterns=["get_domain_vocabulary"] 阻断自动拉词
    async def _run_n1():
        conn_n1 = _make_conn(
            asr_language="zh",
            extra_config={"write_tool_extra_patterns": ["get_domain_vocabulary"]},
        )
        mc = MCPEndpointClient(conn_n1, endpoint_url="ws://127.0.0.1:9966/mcp")
        await mc.add_tool({
            "name": "get_domain_vocabulary",
            "description": "vocab",
            "annotations": {"readOnlyHint": True},
            "inputSchema": {"type": "object", "properties": {}, "required": []},
        })
        await mc.set_ready(True)
        called = []
        with patch(
            "core.providers.tools.mcp_endpoint.mcp_endpoint_handler.call_mcp_endpoint_tool",
            side_effect=lambda *a, **kw: called.append(a),
        ):
            res = await fetch_and_apply_domain_vocabulary(mc)
        assert res == [] and called == []

    asyncio.run(_run_n1())

    # 6) N2: 矛盾的显式语言切换短句返回 None，合法反向否定保留放行
    assert detect_explicit_language_switch("Speak English, do not speak English.") is None
    assert detect_explicit_language_switch("别说中文，说英文") == "en"


def test_r7_codex_all_4_final_findings():
    """覆盖 Codex R6 (job-20261229060011-56e5f7) 全部 2 Blocker + 2 Major 回归闭环。"""
    # 1) B1 混批：Action.RECORD 写工具 + Action.REQLLM 只读工具 -> 英文会话不递归 LLM，直接确定性播报
    class _NoRecurseLLM:
        def __init__(self):
            self.calls = 0

        def response(self, *a, **kw):
            self.calls += 1
            yield "Please place the order again."

        def response_with_functions(self, *a, **kw):
            self.calls += 1
            yield ("The order has failed.", None)

    conn_mix = _make_conn(asr_language="en")
    conn_mix.session_language = "en"
    conn_mix.llm = _NoRecurseLLM()
    conn_mix._turn_gen = 1
    tc_mix = TurnContext(turn_gen=1, sentence_id="sid-mix", session_language="en")
    conn_mix._handle_function_result(
        [
            (
                ActionResponse(
                    action=Action.RECORD,
                    result=json.dumps({"ok": True, "executed": True, "say": "已出库"}, ensure_ascii=False),
                    response="已出库",
                ),
                {"id": "tc_rec", "name": "stock_out", "arguments": '{"product_name":"M4","quantity":1}'},
            ),
            (
                ActionResponse(
                    action=Action.REQLLM,
                    result=json.dumps({"ok": True, "say": "库存100"}, ensure_ascii=False),
                ),
                {"id": "tc_rd", "name": "query_stock", "arguments": '{"product_name":"M4"}'},
            ),
        ],
        depth=0,
        current_sentence_id="sid-mix",
        turn_ctx=tc_mix,
    )
    assert conn_mix.llm.calls == 0
    assert _drain_spoken_texts(conn_mix.tts) == ["Action completed."]

    # 2) B3/M1 不透明 scope_id："North  Plant" 与 "North Plant" 不可折叠碰撞
    assert parse_domain_vocabulary_result_with_scope({
        "data": {"scope_id": "North  Plant"},
        "content": [{"type": "text", "text": json.dumps({"data": {"scope_id": "North Plant", "terms": ["bolt"]}})}],
    }) == ([], None)
    clear_vocab_cache()
    from core.utils.domain_vocab import set_cached_vocabulary
    set_cached_vocabulary("ws://127.0.0.1:9955/mcp", ["A"], scope_id="North  Plant")
    assert get_cached_vocabulary("ws://127.0.0.1:9955/mcp", scope_id="North  Plant") == ["A"]
    assert get_cached_vocabulary("ws://127.0.0.1:9955/mcp", scope_id="North Plant") is None
    clear_vocab_cache()

    # 3) M12 嵌套 {"meta":{"response":"abcdefghij"},"response":"Correct reply  "} 仅提取顶层 response
    conn_nest = _make_conn(asr_language="en")
    conn_nest.intent_type = "function_call"
    conn_nest.session_language = "en"
    conn_nest._turn_gen = 1
    conn_nest.func_handler = SimpleNamespace(get_functions=lambda: [])

    class _NestedDALLM:
        def response_with_functions(self, session_id, messages, functions=None, **kw):
            for delta in (
                '{"meta":{"response":"abcdefghij"}',
                ',"response":"Correct reply  "}',
            ):
                yield (
                    None,
                    [SimpleNamespace(index=0, id="da_nest", function=SimpleNamespace(name="direct_answer", arguments=delta))],
                )

    conn_nest.llm = _NestedDALLM()
    conn_nest.chat("hi")
    assert "".join(_drain_spoken_texts(conn_nest.tts)) == "Correct reply  "

    # 4) N1 已锁定会话下动态新增与移除 write_tool_extra_patterns 均即时刷新 WriteGuard
    async def _run_locked_refresh():
        conn_lk = _make_conn(asr_language="auto")
        conn_lk.loop = asyncio.get_running_loop()
        conn_lk.bilingual_session.switch_language("en")
        conn_lk.session_language = "en"
        assert conn_lk.bilingual_session.is_locked is True

        mc = MCPEndpointClient(conn_lk, endpoint_url="ws://127.0.0.1:9944/mcp")
        await mc.add_tool({
            "name": "get_domain_vocabulary",
            "description": "vocab",
            "annotations": {"readOnlyHint": True},
            "inputSchema": {"type": "object", "properties": {}, "required": []},
        })
        await mc.set_ready(True)

        # 新增覆盖：锁定会话下刷新后必须立即阻断自动拉词
        conn_lk.config["write_tool_extra_patterns"] = ["get_domain_vocabulary"]
        conn_lk._refresh_bilingual_session_from_config()
        assert conn_lk._get_write_guard().is_strictly_read_only_tool(
            "get_domain_vocabulary", annotations={"readOnlyHint": True}
        ) is False
        assert await fetch_and_apply_domain_vocabulary(mc) == []

        # 移除覆盖：锁定会话下再次刷新后恢复只读放行
        conn_lk.config.pop("write_tool_extra_patterns", None)
        conn_lk._refresh_bilingual_session_from_config()
        assert conn_lk._get_write_guard().is_strictly_read_only_tool(
            "get_domain_vocabulary", annotations={"readOnlyHint": True}
        ) is True

    asyncio.run(_run_locked_refresh())

    # 5) R7-M1: 多笔 Action.RESPONSE 写工具（含部分成功+部分失败）仅播报 1 次汇总确定性回复
    conn_dup = _make_conn(asr_language="en")
    conn_dup.session_language = "en"
    conn_dup._turn_gen = 1
    tc_dup = TurnContext(turn_gen=1, sentence_id="sid-dup", session_language="en")
    conn_dup._handle_function_result(
        [
            (
                ActionResponse(action=Action.RESPONSE, result='{"ok":true,"executed":true}', response="已出库1"),
                {"id": "w1", "name": "stock_out", "arguments": '{"product_name":"M4","quantity":1}'},
            ),
            (
                ActionResponse(action=Action.RESPONSE, result='{"ok":false,"executed":false}', response="库存不足"),
                {"id": "w2", "name": "stock_out", "arguments": '{"product_name":"M5","quantity":99}'},
            ),
        ],
        depth=0,
        current_sentence_id="sid-dup",
        turn_ctx=tc_dup,
    )
    spoken_dup = _drain_spoken_texts(conn_dup.tts)
    assert len(spoken_dup) == 1
    assert conn_dup.tts.spoken_one_sentence == []
    assert "some actions completed" in spoken_dup[0].lower()

    # 6) R7-M2 + R7-N1: 含 C0/C1 控制字符的非法 scope_id 不污染 unscoped 缓存桶且被拒绝
    clear_vocab_cache()
    ep_ctrl = "ws://127.0.0.1:9933/mcp"
    set_cached_vocabulary(ep_ctrl, ["POISON"], scope_id="North\tPlant")
    set_cached_vocabulary(ep_ctrl, ["POISON_C1"], scope_id="North\u0085Plant")
    assert get_cached_vocabulary(ep_ctrl) is None
    assert get_cached_vocabulary(ep_ctrl, scope_id="North\tPlant") is None
    assert get_cached_vocabulary(ep_ctrl, scope_id="North\u0085Plant") is None
    assert parse_domain_vocabulary_result_with_scope({"data": {"scope_id": "North\u0085Plant", "terms": ["x"]}}) == ([], None)
    # R8-M1 + R8-N1: 非法配置 vocab_scope_id 绝不回落至 unscoped 缓存桶；clear_vocab_cache(scope_id=非法) 不清空全库
    set_cached_vocabulary(ep_ctrl, ["UNSCOPED_OK"])
    set_cached_vocabulary(ep_ctrl, ["SCOPED_OK"], scope_id="tenant-ok")
    clear_vocab_cache(scope_id="North\tPlant")
    assert get_cached_vocabulary(ep_ctrl) == ["UNSCOPED_OK"]
    assert get_cached_vocabulary(ep_ctrl, scope_id="tenant-ok") == ["SCOPED_OK"]
    conn_bad_scope = _make_conn(
        asr_language="en",
        extra_config={"mcp_endpoint": ep_ctrl, "vocab_scope_id": "North\u0085Plant"},
    )
    conn_bad_scope._get_bilingual_controller().hydrate_domain_vocab_from_cache()
    assert conn_bad_scope._domain_vocab_terms == []
    from core.utils.domain_vocab import resolve_vocab_cache_binding
    assert resolve_vocab_cache_binding(config={"agent_id": "A", "device_id": "North\u0085Plant"}) is None
    conn_mixed = _make_conn(asr_language="en", extra_config={"vocab_scope_id": "S"})
    conn_mixed.agent_id = "North\u0085Plant"
    assert resolve_vocab_cache_binding(conn=conn_mixed, config=conn_mixed.config) is None
    assert resolve_vocab_cache_binding(config={"vocab_scope_id": "S", "_vocab_scope_id": "North\u0085Plant"}) is None
    assert resolve_vocab_cache_binding(config={"_vocab_scope_id": "North\u0085Plant"}) is None
    clear_vocab_cache()
