# 双语会话与自定义 MCP 业务改造指南

面向开发者 / 方案工程师：说明哪些能力开箱即用，以及将本分支接到自有 MCP 业务（如智能家居、工控、客服、仓管）时的最小配置与 4B 模型调优经验。

## 一、零配置开箱即用能力

- **`hello.language` 多语种会话锁定**：客户端握手传 `language`（如 `zh` / `en` / `auto` / `zh-CN` / `en-US` / `ja`），单连接隔离生效，绝不修改共享 `asr.language`；支持会话内显式语音切换口令；`auto` 阶段严守零热词。
- **动态词表 `get_domain_vocabulary`**：MCP 接入点暴露只读工具 `get_domain_vocabulary` 时，服务端自动隐藏该内部工具、按 endpoint 做进程级 TTL 缓存，并在重连握手期立即注入 OVS ASR `context`（中文全词表 / 非中文仅保留 ASCII 型号与词元）。
- **Watcher 触屏 / 旋钮选单**：任意工具返回 `{ok: false, say_kind: "ask", data: {candidates: [...]}}` 契约即可自动建立选单、推送屏幕卡片并支持语音序号/触摸点击确定性执行（不经 LLM 二次猜测）。
- **`RawToolLeakGuard`**：`depth == 0` 自动缓冲以 `{` / `<tool_call` / ```` ``` ```` 开头的疑似畸形裸 JSON 工具调用并触发 1 次轻量重试或本地化兜底；正常纯文本首字直出、0 延迟。
- **`CJKBackflowGuard` 双层防中文回流**：非中文会话收到含 CJK 的工具返回时，Layer 1 在 `tool` 消息末尾追加近因提醒（不破坏 KV Prefix Cache）；Layer 2 仅在 `depth > 0` 仍含 CJK 时触发 0-tools 轻量翻译兜底并在后台重预热主前缀。
- **设备 MCP 预热防抢跑**：客户端声明 `features.mcp=true` 时，前缀预热自动等待设备 MCP 就绪（超时兜底），真实 `chat()` 开始即取消挂起预热，避免抢占 GPU。

## 二、面向 4B 小模型的 5 条实战调优法则

1. **别把实体 / SKU 清单塞进 Prompt**：走只读 MCP 工具 `get_domain_vocabulary` 动态注入 ASR `context`，既控 Prompt 长度又避免重连丢失热词。
2. **歧义交后端返回 `candidates` 弹卡片**：让后端工具在多候选命中时返回 `say_kind="ask"` + `candidates`，别让 4B 在自由文本里猜选哪个对象。
3. **写操作必须回 `executed` 布尔值**：如 `{"ok": true, "executed": true, "say": "..."}`（或失败/超时回 `executed: false` / `"unknown"`），防止小模型空结果幻觉谎报成功；非默认业务写动词通过 `write_intent_extra_verbs` 和 `write_tool_extra_patterns` 扩展，无需改代码。
4. **多语种只需配 `prompt_en` / `prompts_by_language`**：填入 `agent-base-prompt.txt` 的 `<identity>{{base_prompt}}</identity>`，完整保留原生模板的 `<core_rules>`、`<tts_format_constraints>`、`<tool_and_knowledge>` 与 `<context>`。
5. **推荐关键运行参数**：`temperature=0.15` 降低工具参数漂移；`llm_prefix_warmup_wait_device_mcp_sec=1.5` 避开服务端 MCP 与设备 MCP 的到达时差；通过 `hidden_llm_tools` 隐藏仅给服务端内部使用的元工具。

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
