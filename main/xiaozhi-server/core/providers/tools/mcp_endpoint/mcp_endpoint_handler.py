"""MCP接入点处理器"""

import json
import asyncio
import inspect
import re
from typing import Optional
import websockets
from config.logger import setup_logging
from core.utils.domain_vocab import (
    DEFAULT_VOCAB_CACHE_TTL_SEC,
    DEFAULT_VOCAB_LIMIT,
    DEFAULT_VOCAB_TOOL_NAME,
    get_cached_vocabulary,
    parse_domain_vocabulary_result_with_scope,
    redact_url_credentials,
    resolve_explicit_vocab_scope_id,
    resolve_vocab_cache_binding,
    set_cached_vocabulary,
)
from core.utils.write_guard import WriteGuard
from .mcp_endpoint_client import MCPEndpointClient

TAG = __name__
logger = setup_logging()

# 单个 MCP 工具调用的默认超时（秒）。设备端约 10s 收不到音频就主动断线，
# 所以工具这一轮必须在 10s 内出结果；留 2s 给 LLM 二次组织话术 + TTS 首包。
# 可用配置键 mcp_tool_call_timeout_sec 覆盖。
DEFAULT_MCP_TOOL_CALL_TIMEOUT = 8
# 超时时回给 LLM 的结构化结果，字段与备品 WMS Provider 的返回体一致，
# 让 LLM 按提示词第 9 条直接照搬 say 播报，而不是把空异常吞成"网络问题"。
#
# 超时只删掉本地 Future（mcp_endpoint_client.cleanup_call_result），远端可能
# 已经执行完了。所以「超时」不等于「没执行」：
#   - 只读工具：重试无副作用，executed=False 是安全的说法；
#   - 写工具：executed 必须是 "unknown"，否则 LLM 会告诉用户"没执行"，
#     用户再说一次就可能重复入库/出库。
MCP_TOOL_TIMEOUT_RESULT = {
    "ok": False,
    "executed": False,
    "say": "查询超时，请稍后再试",
    "say_kind": "tell",
    "error": "tool_timeout",
}
MCP_TOOL_TIMEOUT_RESULT_WRITE = {
    "ok": False,
    "executed": "unknown",
    "say": "操作超时，执行结果未知，请先到系统里核对库存，再决定是否重试",
    "say_kind": "tell",
    "error": "tool_timeout",
    "notice": "执行状态未知",
}
def is_write_tool(
    tool_name: str, annotations=None, write_guard=None, *, original_name=None
) -> bool:
    """工具是否应按写操作对待（与 WriteGuard.is_write_tool 保持单一事实来源，支持连接级扩展配置）。"""
    if write_guard is not None and hasattr(write_guard, "is_write_tool"):
        return write_guard.is_write_tool(
            tool_name, annotations=annotations, original_name=original_name
        )
    return WriteGuard.is_write_tool(
        tool_name, annotations=annotations, original_name=original_name
    )


def timeout_result_for(
    tool_name: str, annotations=None, write_guard=None, *, original_name=None
):
    """按工具名（及 MCP annotations.readOnlyHint 与连接扩展写模式）挑超时结果体。"""
    if is_write_tool(
        tool_name,
        annotations=annotations,
        write_guard=write_guard,
        original_name=original_name,
    ):
        return MCP_TOOL_TIMEOUT_RESULT_WRITE, "写操作/无法判断"
    return MCP_TOOL_TIMEOUT_RESULT, "只读操作"


def _can_auto_fetch_domain_vocab(mcp_client: Optional[MCPEndpointClient]) -> bool:
    """校验是否允许自动调用 ``get_domain_vocabulary``：
    必须同时满足精确原始 MCP 名、显式 ``annotations.readOnlyHint is True``、
    以及通过连接级 ``WriteGuard.is_strictly_read_only_tool``（不被 ``write_tool_extra_patterns`` 覆写为写）。
    """
    if mcp_client is None or not mcp_client.is_exact_readonly_tool(DEFAULT_VOCAB_TOOL_NAME):
        return False
    conn = getattr(mcp_client, "conn", None)
    get_wg = getattr(conn, "_get_write_guard", None) if conn is not None else None
    if callable(get_wg):
        wg = get_wg()
        tools_map = getattr(mcp_client, "tools", None)
        tool_entry = tools_map.get(DEFAULT_VOCAB_TOOL_NAME) if isinstance(tools_map, dict) else None
        ann = tool_entry.get("annotations") if isinstance(tool_entry, dict) else None
        orig = mcp_client.name_mapping.get(DEFAULT_VOCAB_TOOL_NAME)
        if not wg.is_strictly_read_only_tool(
            DEFAULT_VOCAB_TOOL_NAME, annotations=ann, original_name=orig
        ):
            return False
    return True


async def connect_mcp_endpoint(mcp_endpoint_url: str, conn=None) -> MCPEndpointClient:
    """连接到MCP接入点"""
    if not mcp_endpoint_url or "你的" in mcp_endpoint_url or mcp_endpoint_url == "null":
        return None

    try:
        websocket = await websockets.connect(mcp_endpoint_url)

        mcp_client = MCPEndpointClient(conn, endpoint_url=mcp_endpoint_url)
        mcp_client.set_websocket(websocket)

        # 启动消息监听器
        asyncio.create_task(_message_listener(mcp_client))

        # 发送初始化消息
        await send_mcp_endpoint_initialize(mcp_client)

        # 发送初始化完成通知
        await send_mcp_endpoint_notification(mcp_client, "notifications/initialized")

        # 获取工具列表
        await send_mcp_endpoint_tools_list(mcp_client)

        logger.bind(tag=TAG).info("MCP接入点连接成功")
        return mcp_client

    except Exception as e:
        logger.bind(tag=TAG).error(f"连接MCP接入点失败: {e}")
        return None


async def _message_listener(mcp_client: MCPEndpointClient):
    """监听MCP接入点消息"""
    try:
        async for message in mcp_client.websocket:
            await handle_mcp_endpoint_message(mcp_client, message)
    except websockets.exceptions.ConnectionClosed:
        logger.bind(tag=TAG).info("MCP接入点连接已关闭")
    except Exception as e:
        logger.bind(tag=TAG).error(f"MCP接入点消息监听器错误: {e}")
    finally:
        await mcp_client.set_ready(False)


async def handle_mcp_endpoint_message(mcp_client: MCPEndpointClient, message: str):
    """处理MCP接入点消息"""
    try:
        payload = json.loads(message)
        logger.bind(tag=TAG).debug(f"收到MCP接入点消息: {payload}")

        if not isinstance(payload, dict):
            logger.bind(tag=TAG).error("MCP接入点消息格式错误")
            return

        # Handle result
        if "result" in payload:
            result = payload["result"]
            # 安全地获取消息ID，如果为None则使用0
            msg_id_raw = payload.get("id")
            msg_id = int(msg_id_raw) if msg_id_raw is not None else 0

            # Check for tool call response first
            if msg_id in mcp_client.call_results:
                logger.bind(tag=TAG).debug(
                    f"收到工具调用响应，ID: {msg_id}, 结果: {result}"
                )
                await mcp_client.resolve_call_result(msg_id, result)
                return

            if msg_id == 1:  # mcpInitializeID
                logger.bind(tag=TAG).debug("收到MCP接入点初始化响应")
                if result is not None and isinstance(result, dict):
                    server_info = result.get("serverInfo")
                    if isinstance(server_info, dict):
                        name = server_info.get("name")
                        version = server_info.get("version")
                        logger.bind(tag=TAG).info(
                            f"MCP接入点服务器信息: name={name}, version={version}"
                        )
                else:
                    logger.bind(tag=TAG).warning(
                        "MCP接入点初始化响应结果为空或格式错误"
                    )
                return

            elif msg_id == 2:  # mcpToolsListID
                logger.bind(tag=TAG).debug("收到MCP接入点工具列表响应")
                if (
                    result is not None
                    and isinstance(result, dict)
                    and "tools" in result
                ):
                    tools_data = result["tools"]
                    if not isinstance(tools_data, list):
                        logger.bind(tag=TAG).error("工具列表格式错误")
                        return

                    logger.bind(tag=TAG).info(
                        f"MCP接入点支持的工具数量: {len(tools_data)}"
                    )

                    for i, tool in enumerate(tools_data):
                        if not isinstance(tool, dict):
                            continue

                        name = tool.get("name", "")
                        description = tool.get("description", "")
                        input_schema = {
                            "type": "object",
                            "properties": {},
                            "required": [],
                        }

                        if "inputSchema" in tool and isinstance(
                            tool["inputSchema"], dict
                        ):
                            schema = tool["inputSchema"]
                            input_schema["type"] = schema.get("type", "object")
                            input_schema["properties"] = schema.get("properties", {})
                            input_schema["required"] = [
                                s
                                for s in schema.get("required", [])
                                if isinstance(s, str)
                            ]

                        new_tool = {
                            "name": name,
                            "description": description,
                            "inputSchema": input_schema,
                        }
                        if isinstance(tool.get("annotations"), dict):
                            new_tool["annotations"] = dict(tool["annotations"])
                        await mcp_client.add_tool(new_tool)
                        logger.bind(tag=TAG).debug(f"MCP接入点工具 #{i+1}: {name}")

                    # 替换所有工具描述中的工具名称
                    for tool_data in mcp_client.tools.values():
                        if "description" in tool_data:
                            description = tool_data["description"]
                            # 遍历所有工具名称进行替换
                            for (
                                sanitized_name,
                                original_name,
                            ) in mcp_client.name_mapping.items():
                                description = description.replace(
                                    original_name, sanitized_name
                                )
                            tool_data["description"] = description

                    next_cursor = (
                        result.get("nextCursor", "") if result is not None else ""
                    )
                    if next_cursor:
                        logger.bind(tag=TAG).info(
                            f"有更多工具，nextCursor: {next_cursor}"
                        )
                        await send_mcp_endpoint_tools_list_continue(
                            mcp_client, next_cursor
                        )
                    else:
                        await mcp_client.set_ready(True)
                        logger.bind(tag=TAG).info(
                            "所有MCP接入点工具已获取，客户端准备就绪"
                        )

                        # 刷新工具缓存，确保MCP接入点工具被包含在函数列表中
                        if (
                            hasattr(mcp_client, "conn")
                            and mcp_client.conn
                            and hasattr(mcp_client.conn, "func_handler")
                            and mcp_client.conn.func_handler
                        ):
                            mcp_client.conn.func_handler.tool_manager.refresh_tools()
                            mcp_client.conn.func_handler.current_support_functions()

                        logger.bind(tag=TAG).info(
                            f"MCP接入点工具获取完成，共 {len(mcp_client.tools)} 个工具"
                        )

                        # 仅当接入点暴露精确同名、显式只读且未被连接级写规则覆盖的内部词表工具时才后台异步拉取
                        if _can_auto_fetch_domain_vocab(mcp_client):
                            asyncio.create_task(
                                fetch_and_apply_domain_vocabulary(mcp_client)
                            )
                        elif mcp_client.has_tool(DEFAULT_VOCAB_TOOL_NAME):
                            logger.bind(tag=TAG).warning(
                                f"跳过自动拉取词表工具 {DEFAULT_VOCAB_TOOL_NAME}：未通过精确原始名/严格只读门禁"
                            )
                else:
                    logger.bind(tag=TAG).warning(
                        "MCP接入点工具列表响应结果为空或格式错误"
                    )
                return

        # Handle method calls (requests from the endpoint)
        elif "method" in payload:
            method = payload["method"]
            logger.bind(tag=TAG).info(f"收到MCP接入点请求: {method}")

        elif "error" in payload:
            error_data = payload["error"]
            error_msg = error_data.get("message", "未知错误")
            logger.bind(tag=TAG).error(f"收到MCP接入点错误响应: {error_msg}")

            # 安全地获取消息ID，如果为None则使用0
            msg_id_raw = payload.get("id")
            msg_id = int(msg_id_raw) if msg_id_raw is not None else 0

            if msg_id in mcp_client.call_results:
                await mcp_client.reject_call_result(
                    msg_id, Exception(f"MCP接入点错误: {error_msg}")
                )

    except json.JSONDecodeError as e:
        logger.bind(tag=TAG).error(f"MCP接入点消息JSON解析失败: {e}")
    except Exception as e:
        logger.bind(tag=TAG).error(f"处理MCP接入点消息时出错: {e}")
        import traceback

        logger.bind(tag=TAG).error(f"错误详情: {traceback.format_exc()}")


async def send_mcp_endpoint_initialize(mcp_client: MCPEndpointClient):
    """发送MCP接入点初始化消息"""
    payload = {
        "jsonrpc": "2.0",
        "id": 1,  # mcpInitializeID
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "roots": {"listChanged": True},
                "sampling": {},
            },
            "clientInfo": {
                "name": "XiaozhiMCPEndpointClient",
                "version": "1.0.0",
            },
        },
    }
    message = json.dumps(payload)
    logger.bind(tag=TAG).info("发送MCP接入点初始化消息")
    await mcp_client.send_message(message)


async def send_mcp_endpoint_notification(mcp_client: MCPEndpointClient, method: str):
    """发送MCP接入点通知消息"""
    payload = {
        "jsonrpc": "2.0",
        "method": method,
        "params": {},
    }
    message = json.dumps(payload)
    logger.bind(tag=TAG).debug(f"发送MCP接入点通知: {method}")
    await mcp_client.send_message(message)


async def send_mcp_endpoint_tools_list(mcp_client: MCPEndpointClient):
    """发送MCP接入点工具列表请求"""
    payload = {
        "jsonrpc": "2.0",
        "id": 2,  # mcpToolsListID
        "method": "tools/list",
    }
    message = json.dumps(payload)
    logger.bind(tag=TAG).debug("发送MCP接入点工具列表请求")
    await mcp_client.send_message(message)


async def send_mcp_endpoint_tools_list_continue(
    mcp_client: MCPEndpointClient, cursor: str
):
    """发送带有cursor的MCP接入点工具列表请求"""
    payload = {
        "jsonrpc": "2.0",
        "id": 2,  # mcpToolsListID (same ID for continuation)
        "method": "tools/list",
        "params": {"cursor": cursor},
    }
    message = json.dumps(payload)
    logger.bind(tag=TAG).info(f"发送带cursor的MCP接入点工具列表请求: {cursor}")
    await mcp_client.send_message(message)


async def call_mcp_endpoint_tool(
    mcp_client: MCPEndpointClient,
    tool_name: str,
    args: str = "{}",
    timeout: int = DEFAULT_MCP_TOOL_CALL_TIMEOUT,
    *,
    return_raw_envelope: bool = False,
):
    """
    调用指定的MCP接入点工具，并等待响应

    超时不再抛 TimeoutError（上层只会把它记成一条错误信息为空的 ERROR，
    再回一句"网络遇到点问题"），而是返回结构化的工具结果字符串，让 LLM
    照搬其中的 say 播报。
    """
    if not await mcp_client.is_ready():
        raise RuntimeError("MCP接入点客户端尚未准备就绪")

    if not mcp_client.has_tool(tool_name):
        raise ValueError(f"工具 {tool_name} 不存在")

    tool_call_id = await mcp_client.get_next_id()
    result_future = asyncio.Future()
    await mcp_client.register_call_result_future(tool_call_id, result_future)

    # 处理参数
    try:
        if isinstance(args, str):
            # 确保字符串是有效的JSON
            if not args.strip():
                arguments = {}
            else:
                try:
                    # 尝试直接解析
                    arguments = json.loads(args)
                except json.JSONDecodeError:
                    # 如果解析失败，尝试合并多个JSON对象
                    try:
                        # 使用正则表达式匹配所有JSON对象
                        json_objects = re.findall(r"\{[^{}]*\}", args)
                        if len(json_objects) > 1:
                            # 合并所有JSON对象
                            merged_dict = {}
                            for json_str in json_objects:
                                try:
                                    obj = json.loads(json_str)
                                    if isinstance(obj, dict):
                                        merged_dict.update(obj)
                                except json.JSONDecodeError:
                                    continue
                            if merged_dict:
                                arguments = merged_dict
                            else:
                                raise ValueError(f"无法解析任何有效的JSON对象: {args}")
                        else:
                            raise ValueError(f"参数JSON解析失败: {args}")
                    except Exception as e:
                        logger.bind(tag=TAG).error(
                            f"参数JSON解析失败: {str(e)}, 原始参数: {args}"
                        )
                        raise ValueError(f"参数JSON解析失败: {str(e)}")
        elif isinstance(args, dict):
            arguments = args
        else:
            raise ValueError(f"参数类型错误，期望字符串或字典，实际类型: {type(args)}")

        # 确保参数是字典类型
        if not isinstance(arguments, dict):
            raise ValueError(f"参数必须是字典类型，实际类型: {type(arguments)}")

    except Exception as e:
        if not isinstance(e, ValueError):
            raise ValueError(f"参数处理失败: {str(e)}")
        raise e

    actual_name = mcp_client.name_mapping.get(tool_name, tool_name)
    payload = {
        "jsonrpc": "2.0",
        "id": tool_call_id,
        "method": "tools/call",
        "params": {"name": actual_name, "arguments": arguments},
    }

    message = json.dumps(payload)
    logger.bind(tag=TAG).info(
        f"发送MCP接入点工具调用请求: {actual_name}，参数: {json.dumps(arguments, ensure_ascii=False)}"
    )
    await mcp_client.send_message(message)

    try:
        # Wait for response or timeout
        raw_result = await asyncio.wait_for(result_future, timeout=timeout)
        logger.bind(tag=TAG).info(
            f"MCP接入点工具调用 {actual_name} 成功，原始结果: {raw_result}"
        )

        if return_raw_envelope:
            return raw_result

        if isinstance(raw_result, dict):
            if raw_result.get("isError") is True:
                error_msg = raw_result.get(
                    "error", "工具调用返回错误，但未提供具体错误信息"
                )
                raise RuntimeError(f"工具调用错误: {error_msg}")

            content = raw_result.get("content")
            if isinstance(content, list) and len(content) > 0:
                if isinstance(content[0], dict) and "text" in content[0]:
                    # 直接返回文本内容，不进行JSON解析
                    return content[0]["text"]
        # 如果结果不是预期的格式，将其转换为字符串
        return str(raw_result)
    except asyncio.TimeoutError:
        await mcp_client.cleanup_call_result(tool_call_id)
        tools_map = getattr(mcp_client, "tools", None)
        tool_entry = tools_map.get(tool_name) if isinstance(tools_map, dict) else None
        tool_annotations = tool_entry.get("annotations") if isinstance(tool_entry, dict) else None
        conn_obj = getattr(mcp_client, "conn", None)
        get_wg = getattr(conn_obj, "_get_write_guard", None) if conn_obj is not None else None
        wg = get_wg() if callable(get_wg) else None
        result, kind = timeout_result_for(
            tool_name,
            annotations=tool_annotations,
            write_guard=wg,
            original_name=actual_name,
        )
        logger.bind(tag=TAG).warning(
            f"MCP接入点工具调用 {actual_name} 超时（{timeout}秒），按{kind}处理，"
            f"executed={result['executed']}，返回可播报的超时结果"
        )
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        await mcp_client.cleanup_call_result(tool_call_id)
        raise e


async def fetch_and_apply_domain_vocabulary(
    mcp_client: MCPEndpointClient,
    *,
    limit: int = DEFAULT_VOCAB_LIMIT,
) -> list:
    """后台异步调用 ``get_domain_vocabulary``（按 ``(endpoint_url, namespace, scope_id)`` 隔离缓存）
    并将词表挂载到 ``mcp_client.conn``。

    安全约束：
    - 仅允许精确原始 MCP 名称 ``get_domain_vocabulary`` 且显式 ``annotations.readOnlyHint is True``；
    - 严格分离服务端权威 ``scope`` 与本地 ``local`` 缓存命名空间，配置 ``vocab_scope_id`` 与返回
      ``scope_id`` 冲突时直接拒绝装载；
    - INFO 日志对 ``endpoint_url`` 脱敏（去除 query string 与 userinfo 凭证）；
    - ``auto`` 未锁定阶段只缓存词表，绝不向 OVS 发送热词。
    """
    if not _can_auto_fetch_domain_vocab(mcp_client):
        if mcp_client is not None and mcp_client.has_tool(DEFAULT_VOCAB_TOOL_NAME):
            logger.bind(tag=TAG).warning(
                f"拒绝自动调用 {DEFAULT_VOCAB_TOOL_NAME}：未通过精确原始名/严格只读门禁"
            )
        return []

    conn = getattr(mcp_client, "conn", None)
    cfg = getattr(conn, "config", None) or {}
    endpoint_url = getattr(mcp_client, "endpoint_url", "") or cfg.get("mcp_endpoint", "")
    safe_endpoint = redact_url_credentials(endpoint_url)
    binding = resolve_vocab_cache_binding(conn=conn, config=cfg)
    if binding is None:
        logger.bind(tag=TAG).warning("动态词表作用域配置非法（含控制字符或非字符串），拒绝装载")
        return []
    cache_ns, cache_scope = binding
    explicit_scope = cache_scope if cache_ns == "scope" else ""
    try:
        ttl_sec = float(cfg.get("domain_vocab_cache_ttl_sec", DEFAULT_VOCAB_CACHE_TTL_SEC))
    except (TypeError, ValueError):
        ttl_sec = DEFAULT_VOCAB_CACHE_TTL_SEC

    terms = get_cached_vocabulary(
        endpoint_url, scope_id=cache_scope, scope_namespace=cache_ns, ttl_sec=ttl_sec
    )
    if terms is None:
        try:
            timeout = int(
                cfg.get("mcp_tool_call_timeout_sec", DEFAULT_MCP_TOOL_CALL_TIMEOUT)
            )
            call_kwargs = {"timeout": timeout}
            try:
                if "return_raw_envelope" in inspect.signature(call_mcp_endpoint_tool).parameters:
                    call_kwargs["return_raw_envelope"] = True
            except (TypeError, ValueError):
                pass
            raw = await call_mcp_endpoint_tool(
                mcp_client,
                DEFAULT_VOCAB_TOOL_NAME,
                json.dumps({"limit": int(limit)}),
                **call_kwargs,
            )
            terms, returned_scope = parse_domain_vocabulary_result_with_scope(raw)
            if explicit_scope and returned_scope and returned_scope != explicit_scope:
                logger.bind(tag=TAG).warning(
                    f"动态词表作用域冲突（configured={explicit_scope!r}, returned={returned_scope!r}），拒绝装载"
                )
                return []
            if returned_scope:
                store_ns, store_scope = "scope", returned_scope
            elif explicit_scope:
                store_ns, store_scope = "scope", explicit_scope
            else:
                store_ns, store_scope = "local", cache_scope
            if endpoint_url and terms:
                set_cached_vocabulary(
                    endpoint_url,
                    terms,
                    scope_id=store_scope,
                    scope_namespace=store_ns,
                    ttl_sec=ttl_sec,
                )
                if returned_scope and conn is not None:
                    # 记录服务端返回的权威租户 scope_id，供同连接后续读取/重连复用
                    conn._vocab_scope_id = returned_scope
            logger.bind(tag=TAG).info(
                f"动态词表拉取完成: {len(terms)} 条 "
                f"(endpoint={safe_endpoint}, scope={store_ns}:{store_scope or 'default'})"
            )
        except Exception as e:
            logger.bind(tag=TAG).warning(f"动态词表拉取失败（降级无热词）: {e}")
            return []
    else:
        logger.bind(tag=TAG).debug(
            f"动态词表命中进程级 TTL 缓存: {len(terms)} 条 (scope={cache_ns}:{cache_scope or 'default'})"
        )

    if conn is not None and terms:
        setter = getattr(conn, "set_domain_vocabulary", None)
        if callable(setter):
            setter(terms)
        else:
            conn._domain_vocab_terms = list(terms)
    return terms
