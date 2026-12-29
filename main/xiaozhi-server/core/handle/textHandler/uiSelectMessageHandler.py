import asyncio
from typing import Dict, Any, TYPE_CHECKING

if TYPE_CHECKING:
    from core.connection import ConnectionHandler
from core.handle.textMessageHandler import TextMessageHandler
from core.handle.textMessageType import TextMessageType

TAG = __name__


class UiSelectTextMessageHandler(TextMessageHandler):
    """设备触摸/旋钮选单回传事件处理器（ui_select）。"""

    @property
    def message_type(self) -> TextMessageType:
        return TextMessageType.UI_SELECT

    async def handle(self, conn: "ConnectionHandler", msg_json: Dict[str, Any]) -> None:
        conn.logger.bind(tag=TAG).info(f"[UI-Select] 收到设备选择事件: {msg_json}")
        # 在事件循环收到事件瞬间捕获 listen_gen，防止 executor 排队延迟后误取消新一轮 listen
        captured_listen_gen = getattr(conn, "_listen_gen", 0)
        if getattr(conn, "executor", None) is not None:
            conn.executor.submit(
                conn.handle_ui_select_event,
                msg_json,
                expected_listen_gen=captured_listen_gen,
            )
        else:
            await asyncio.to_thread(
                conn.handle_ui_select_event,
                msg_json,
                expected_listen_gen=captured_listen_gen,
            )
