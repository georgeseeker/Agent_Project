"""
Streamlit UI for the Agent application.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Add project root to Python path
_project_root = Path(__file__).parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import streamlit as st

from app.core.config import load_settings
from app.core.ids import new_request_id, new_thread_id, new_user_id
from app.core.logging import setup_logging, get_logger
from app.bootstrap import build_container, AppContainer
from app.agent.events import AgentEvent

# Initialize logger
logger = get_logger(__name__)


def init_session_state():
    """Initialize Streamlit session state variables."""
    if "user_id" not in st.session_state:
        st.session_state.user_id = new_user_id()

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = new_thread_id()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "location" not in st.session_state:
        st.session_state.location = None

    # Knowledge base toggle state
    if "knowledge_base_enabled" not in st.session_state:
        st.session_state.knowledge_base_enabled = False


def get_container(enable_knowledge_base: bool) -> AppContainer:
    """
    Get or create the application container.

    Args:
        enable_knowledge_base: Whether to enable knowledge base

    Returns:
        Configured AppContainer
    """
    try:
        # Build container with knowledge base flag
        setup_logging("INFO")
        return build_container(enable_knowledge_base=enable_knowledge_base)
    except Exception as e:
        logger.error(f"Failed to build container: {e}")
        raise


def create_context(request_id: str, location: str | None = None):
    """Create AgentContext for the current request."""
    from app.domain.models import AgentContext

    return AgentContext(
        user_id=st.session_state.user_id,
        thread_id=st.session_state.thread_id,
        request_id=request_id,
        tenant_id=st.session_state.get("tenant_id"),
        location=location or st.session_state.get("location"),
    )


def handle_stream(events):
    """Process agent events and update UI."""
    response_container = st.empty()

    full_response = ""
    status_placeholder = st.empty()
    citations = []

    for event in events:
        if event.type == "status":
            status_placeholder.info(event.message)

        elif event.type == "token":
            full_response += event.message
            response_container.markdown(full_response + "▌")

        elif event.type == "tool_start":
            with st.expander(f"🔧 {event.message}", expanded=False):
                st.json(event.data.get("tool_input", {}))

        elif event.type == "tool_end":
            pass

        elif event.type == "citation":
            citations.append(event.data)

        elif event.type == "error":
            st.error(event.message)
            if event.data.get("error_code"):
                st.caption(f"错误编号：{event.data['error_code']}")

        elif event.type == "final":
            status_placeholder.empty()
            if event.message and not full_response:
                full_response = event.message
            response_container.markdown(full_response)

    # Show citations
    if citations:
        with st.expander("📚 参考来源", expanded=False):
            for i, citation in enumerate(citations, 1):
                source = citation.get("source", "未知来源")
                page = citation.get("page")
                title = citation.get("title")
                page_info = f"，第 {page} 页" if page else ""
                title_info = f" - {title}" if title else ""
                st.markdown(f"{i}. **{source}**{page_info}{title_info}")

    return full_response


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="智能助手",
        page_icon="🤖",
        layout="wide",
    )

    init_session_state()

    # Header
    st.title("🤖 智能助手")
    st.caption(f"用户ID: {st.session_state.user_id[:12]}... | 会话ID: {st.session_state.thread_id[:12]}...")

    # Sidebar for settings
    with st.sidebar:
        st.header("设置")

        # Knowledge base toggle
        st.subheader("📚 知识库")
        enable_kb = st.toggle(
            "启用知识库检索",
            value=st.session_state.knowledge_base_enabled,
            help="开启后，Agent 可以检索已索引的文档来回答问题"
        )

        # If toggle changed, rerun
        if enable_kb != st.session_state.knowledge_base_enabled:
            st.session_state.knowledge_base_enabled = enable_kb
            st.rerun()

        # Show status
        if enable_kb:
            st.success("✅ 知识库已启用")
        else:
            st.info("ℹ️ 知识库已禁用")

        st.divider()

        # New chat button
        if st.button("🆕 新建对话", use_container_width=True):
            st.session_state.thread_id = new_thread_id()
            st.session_state.messages = []
            st.rerun()

        # Location setting
        st.subheader("🌤️ 位置设置")
        location_input = st.text_input(
            "所在城市",
            value=st.session_state.get("location") or "",
            placeholder="例如：北京、上海",
            help="用于天气查询",
        )
        if location_input != st.session_state.get("location"):
            st.session_state.location = location_input

        # Clear history
        if st.button("🗑️ 清空历史", use_container_width=True):
            from app.domain.models import AgentContext
            ctx = AgentContext(
                user_id=st.session_state.user_id,
                thread_id=st.session_state.thread_id,
                request_id=new_request_id(),
            )
            # Note: without container, we can't clear history here
            # This is a limitation when knowledge base is disabled
            st.session_state.messages = []
            st.success("历史已清空")

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("输入您的问题..."):
        request_id = new_request_id()

        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        # Get container
        try:
            container = get_container(st.session_state.knowledge_base_enabled)
        except Exception as e:
            st.error(f"初始化失败：{e}")
            return

        # Create context
        context = create_context(request_id, st.session_state.get("location"))

        # Stream response
        with st.chat_message("assistant"):
            with st.spinner("思考中..."):
                try:
                    events = container.agent.stream(prompt, context)
                    response = handle_stream(events)

                    # Save to history
                    if response:
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": response,
                        })

                except Exception as e:
                    logger.exception(f"Request failed: {e}")
                    st.error(f"请求处理失败，请稍后重试。错误编号：{request_id}")


if __name__ == "__main__":
    main()
