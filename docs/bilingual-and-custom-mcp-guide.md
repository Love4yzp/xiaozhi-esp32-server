# 双语会话与自定义 MCP 业务改造指南

面向开发者 / 方案工程师：说明哪些能力开箱即用，以及将本分支接到自有 MCP 业务（如智能家居、工控、客服、仓管）时的最小配置与 4B 模型调优经验。

## 一、零配置开箱即用能力

- **`hello.language` 多语种会话锁定**：客户端握手传 `language`（如 `zh` / `en` / `auto` / `zh-CN` / `en-US` / `ja`），单连接隔离生效，绝不修改共享 `asr.language`；支持会话内显式语音切换口令；`auto` 阶段严守零热词并自动剥离 WS URL 中预置的 `?context=` 参数。
- **动态词表 `get_domain_vocabulary` 与 OVS 安全传输**：
  - 按 **`(endpoint_url, scope_id)`** 做进程级 TTL 缓存分桶（对齐 `warehouse_system#26` 的 `data.scope_id`，防同网关跨租户串词表）；重连握手期命中缓存即可装载（中文全词表 / 非中文仅 ASCII 型号与词元）。
  - 非 ASCII 词表不再塞入 HTTP Header `X-OVS-ASR-Context`（仅严格纯 ASCII 时可选携带），建连后统一经 **WebSocket JSON UTF-8 `config` 首帧**下发；说话中途暂存待发配置，延后至空闲/话语结束再发，防 `re-arm` 截断语音。
  - 词表自动清洗 `\x00` 与控制字符（`[\x00-\x1f\x7f]`），`domain_vocab_max_chars` 严格钳制到 **`[1, 4096]`**。
  - `hidden_llm_tools`（含默认 `get_domain_vocabulary`）不仅隐藏 schema，也在 `UnifiedToolManager.execute_tool()` 执行期硬拦截 LLM 侧调用（不影响服务端内部直调）。
- **Watcher 选单与写操作保护（`#4` + `#5`）**：
  - 任意工具返回 `{ok: false, say_kind: "ask", data: {candidates: [...]}}` 契约即可建选单、推屏幕卡片并按 JSON Schema 严格校验绑定后确定性执行；`ui_select` 事件要求连接在握手期显式协商严格布尔 `features.ui_selector: true`（未协商连接会被拒绝且保留选单）。
  - `WriteGuard` 维护严格三态（`confirmed_success` / `confirmed_not_executed` / `unknown`）；写工具超时保持 `unknown`，同批出现 `partial_write` / `unknown` 时硬阻断后续写操作，绝不谎称未执行或诱导重试造成重复非幂等写。
  - 选单执行完成后的非中文翻译严格走 **0-tools** 模式（彻底禁用全部写工具，杜绝 `stock_out` 类双扣）。
  - `write_intent_extra_verbs` 同步扩展写意图与虚假成功宣称拦截（保留分句否定/疑问排除，默认 `re.escape` 字面匹配，限制条目/长度并拒绝嵌套量词防 ReDoS）。
- **`RawToolLeakGuard`**：`turn_guard` 严格仅解析闭合的 `<tool_call>...</tool_call>` 语法；`RawToolLeakGuard` 通过 `StreamLeakTracker` 不仅拦截开头 `{` / `<tool_call` / ```` ``` ````，也拦截前导普通文本后的流中裸 JSON、任意键顺序（含 `{"arguments":...,"name":...}`）及 `WriteGuard` 重试产出；正常纯文本首字直出、0 延迟。
- **`CJKBackflowGuard` 双层防中文回流**：语种感知——日语（`ja`）合法汉字+假名不误杀且不注入禁汉字规则；其他非汉字语种覆盖 `\uXXXX` Unicode 转义与 `Action.RESPONSE` / `Action.ERROR` / 选单播报旁路。Layer 1 在 `tool` 消息末尾追加近因提醒（保 KV Prefix Cache）；Layer 2 在 `depth > 0` 仍含不合语种中文时走 0-tools 翻译并后台重预热主前缀，翻译失败或仍有残余中文时绝不明文放行中文，统一返回本地化安全兜底。
- **设备 MCP 预热防抢跑**：声明 `features.mcp=true` 时，前缀预热自动等待设备 MCP 就绪（超时兜底），真实 `chat()` 开始即取消挂起预热，避免抢占 GPU。

## 二、面向 4B 小模型的 5 条实战调优法则

1. **别把实体 / SKU 清单塞进 Prompt**：走只读 MCP 工具 `get_domain_vocabulary`（建议返回 `data.scope_id`）动态注入 OVS ASR `config` 首帧，既控 Prompt 长度又防串词表。
2. **歧义交后端返回 `candidates` 弹卡片**：多候选命中时返回 `say_kind="ask"` + `candidates`，别让 4B 在自由文本里猜选对象。
3. **写操作必须回 `executed` 三态**：如 `true` / `false` / `"unknown"`，防止小模型空结果幻觉谎报成功或超时重扣；非默认写动词/工具名通过 `write_intent_extra_verbs` 与 `write_tool_extra_patterns` 扩展。
4. **多语种只需配 `prompt_en` / `prompts_by_language`**：填入 `agent-base-prompt.txt` 的 `<identity>{{base_prompt}}</identity>`，完整保留原生模板的 `<core_rules>`、`<tts_format_constraints>`、`<tool_and_knowledge>` 与 `<context>`。
5. **推荐关键运行参数**：`temperature=0.15` 降低工具参数漂移；`llm_prefix_warmup_wait_device_mcp_sec=1.5` 避开服务端 MCP 与设备 MCP 的到达时差；通过 `hidden_llm_tools` 隔离仅给服务端内部使用的元工具。

## 三、最小 `.config.yaml` 示例（≤15 行）

```yaml
bilingual_auto_lock: true
domain_vocab_cache_ttl_sec: 300
llm_prefix_warmup_enabled: true
llm_prefix_warmup_debounce_sec: 0.2
llm_prefix_warmup_wait_device_mcp_sec: 1.5
hidden_llm_tools:
  - get_domain_vocabulary
prompt_en: "You are a concise, helpful smart-device voice assistant."
tool_call_filler_en: "Checking now."
write_intent_extra_verbs:
  - "关掉"
  - "打开"
write_tool_extra_patterns:
  - "toggle_device"
```
