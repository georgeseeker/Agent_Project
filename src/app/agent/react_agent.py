"""
React Agent implementation.
"""
from __future__ import annotations

import time
from typing import Any, Generator, Iterator

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage, AIMessageChunk

from app.core.config import AppSettings
from app.core.logging import get_logger
from app.core.ids import new_request_id
from app.domain.models import AgentContext
from app.domain.exceptions import AgentExecutionError, ValidationError
from app.domain.ports import ConversationStorePort
from app.agent.events import (
    AgentEvent,
    status_event,
    token_event,
    tool_start_event,
    tool_end_event,
    error_event,
    final_event,
)
from app.agent.middleware import (
    ToolMonitoringMiddleware,
    ModelLoggingMiddleware,
    build_prompt_reporter,
)

logger = get_logger(__name__)


class ReactAgent:
    """
    ReAct-style agent with streaming support.

    Responsibilities:
    - Build and hold the framework agent
    - Receive messages and AgentContext
    - Inject conversation history
    - Execute with streaming
    - Convert framework events to AgentEvent
    - Save messages
    - Handle errors uniformly
    """

    def __init__(
        self,
        model: Any,
        tools: list[Any],
        conversation_store: ConversationStorePort,
        system_prompt: str,
        settings: AppSettings,
    ):
        """
        Initialize the React agent.

        Args:
            model: Chat model
            tools: List of tool functions
            conversation_store: Store for conversation history
            system_prompt: System prompt for the agent
            settings: Application settings
        """
        self._model = model
        self._tools = tools
        self._conversation_store = conversation_store
        self._system_prompt = system_prompt
        self._settings = settings

        # Build the underlying agent
        self._agent = self._build_agent()

        # Middleware
        self._tool_monitor = ToolMonitoringMiddleware()
        self._model_logger = ModelLoggingMiddleware(settings)
        self._prompt_reporter = build_prompt_reporter()

    def _build_agent(self) -> Any:
        """Build the underlying LangChain-style agent."""
        try:
            from langchain_core.tools import tool
        except ImportError as e:
            raise AgentExecutionError(f"LangChain core not installed: {e}") from e

        # Try different import paths
        try:
            from langchain.agents import create_agent
        except ImportError:
            try:
                from langchain.agents import create_react_agent as create_agent
            except ImportError:
                raise AgentExecutionError(
                    "Agent creation function not found. Install: pip install langchain langchain-core"
                )

        # Create tool definitions
        tool_defs = list(self._tools)

        # Build system message
        system_msg = SystemMessage(content=self._system_prompt)

        # Create the agent
        agent = create_agent(
            model=self._model,
            tools=tool_defs,
            system_prompt=self._system_prompt,
        )

        return agent

    def stream(
        self,
        message: str,
        context: AgentContext,
    ) -> Generator[AgentEvent, None, None]:
        """
        Stream agent response as events.

        Args:
            message: User message
            context: Agent context

        Yields:
            AgentEvent objects
        """
        # Input validation
        message = message.strip() if message else ""
        if not message:
            yield error_event("消息不能为空", "EMPTY_MESSAGE")
            return

        if len(message) > 10000:
            yield error_event("消息过长，请缩短后重试", "MESSAGE_TOO_LONG")
            return

        if not context.request_id:
            context = AgentContext(
                user_id=context.user_id,
                thread_id=context.thread_id,
                request_id=new_request_id(),
                tenant_id=context.tenant_id,
                location=context.location,
                locale=context.locale,
                timezone_name=context.timezone_name,
            )

        request_id = context.request_id
        logger.info(f"Agent request: {request_id}, msg_len={len(message)}")

        # Log model input
        self._model_logger.log_model_input(
            model_name=self._settings.chat_model,
            messages=[{"role": "user", "content": message}],
            request_id=request_id,
            user_id=context.user_id,
        )

        try:
            yield status_event("开始处理请求...", {"request_id": request_id})

            # Load conversation history
            history = self._conversation_store.load(
                context.user_id,
                context.thread_id,
            )

            # Build proper messages list for LangGraph agent (create_agent expects "messages")
            langchain_messages: list[BaseMessage] = []
            for h in history:
                role = h.get("role")
                content = h.get("content", "")
                if role == "user":
                    langchain_messages.append(HumanMessage(content=content))
                elif role in ("assistant", "ai"):
                    langchain_messages.append(AIMessage(content=content))
                # system messages from history are ignored here; system prompt is in the agent

            langchain_messages.append(HumanMessage(content=message))

            agent_input = {"messages": langchain_messages}

            # Execute with streaming
            start_time = time.time()
            full_response = ""

            # Use "messages" stream_mode for incremental token streaming from the model node.
            # Fallback to "updates" to guarantee we capture final answer content.
            got_content = False
            try:
                for item in self._agent.stream(agent_input, stream_mode="messages"):
                    # item is typically (message_chunk, metadata)
                    if isinstance(item, tuple) and len(item) >= 1:
                        msg = item[0]
                    else:
                        msg = item

                    if hasattr(msg, "content") and msg.content:
                        text = msg.content if isinstance(msg.content, str) else ""
                        if text:
                            yield token_event(text)
                            full_response += text
                            got_content = True

                    # Detect tool calls in AI message chunks / messages
                    tool_calls = getattr(msg, "tool_calls", None) or getattr(msg, "additional_kwargs", {}).get("tool_calls")
                    if tool_calls:
                        for tc in (tool_calls if isinstance(tool_calls, list) else []):
                            if isinstance(tc, dict):
                                name = tc.get("name") or tc.get("function", {}).get("name")
                                args = tc.get("args") or tc.get("function", {}).get("arguments") or {}
                                if name:
                                    yield tool_start_event(str(name), args if isinstance(args, dict) else {})
            except Exception as stream_err:
                logger.debug(f"messages stream_mode failed or not fully supported, falling back: {stream_err}")

            # If no incremental content captured, use "updates" mode to extract complete messages from nodes
            if not got_content or not full_response.strip():
                try:
                    for chunk in self._agent.stream(agent_input, stream_mode="updates"):
                        if isinstance(chunk, dict):
                            for node_name, node_data in chunk.items():
                                if isinstance(node_data, dict) and "messages" in node_data:
                                    for msg in node_data["messages"]:
                                        if isinstance(msg, (AIMessage, AIMessageChunk)):
                                            # Tool call announcement
                                            tcs = getattr(msg, "tool_calls", None) or []
                                            for tc in (tcs if isinstance(tcs, (list, tuple)) else []):
                                                name = getattr(tc, "name", None) or (tc.get("name") if isinstance(tc, dict) else None)
                                                args = getattr(tc, "args", None) or (tc.get("args") if isinstance(tc, dict) else {})
                                                if name:
                                                    yield tool_start_event(str(name), args if isinstance(args, dict) else {})

                                            content = getattr(msg, "content", "") or ""
                                            if isinstance(content, str) and content.strip():
                                                # Yield only new content (updates gives cumulative or final per step)
                                                delta = content[len(full_response):] if content.startswith(full_response) else content
                                                if delta.strip():
                                                    yield token_event(delta)
                                                    full_response += delta
                                                got_content = True
                                        elif hasattr(msg, "content") and isinstance(msg.content, str) and msg.content.strip():
                                            # Generic message content
                                            if msg.content not in full_response:
                                                yield token_event(msg.content)
                                                full_response += msg.content
                                                got_content = True
                except Exception as updates_err:
                    logger.debug(f"updates fallback also had issue: {updates_err}")

            duration_ms = (time.time() - start_time) * 1000

            # Log model output
            self._model_logger.log_model_output(
                model_name=self._settings.chat_model,
                output=full_response,
                duration_ms=duration_ms,
                request_id=request_id,
                user_id=context.user_id,
            )

            # Save to conversation history
            self._conversation_store.append(
                context.user_id,
                context.thread_id,
                {"role": "user", "content": message},
            )
            self._conversation_store.append(
                context.user_id,
                context.thread_id,
                {"role": "assistant", "content": full_response},
            )

            yield final_event(full_response)

        except Exception as e:
            logger.exception(f"Agent execution failed: {e}")
            yield error_event(
                f"请求处理失败，请稍后重试。错误编号：{request_id}",
                "AGENT_ERROR",
            )

    def invoke(
        self,
        message: str,
        context: AgentContext,
    ) -> str:
        """
        Synchronous invoke (non-streaming).

        Args:
            message: User message
            context: Agent context

        Returns:
            Final response string
        """
        events = list(self.stream(message, context))
        for event in events:
            if event.type == "final":
                return event.message or ""
        return ""

    def clear_history(self, context: AgentContext) -> None:
        """
        Clear conversation history for a thread.

        Args:
            context: Agent context with user_id and thread_id
        """
        self._conversation_store.clear(context.user_id, context.thread_id)
        logger.info(f"Cleared history: user={context.user_id}, thread={context.thread_id}")
