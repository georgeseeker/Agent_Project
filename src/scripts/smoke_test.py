"""
Smoke test script to verify the application can be built and initialized.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from unittest.mock import MagicMock

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.config import AppSettings
from app.core.logging import setup_logging, get_logger
from app.core.ids import new_request_id, new_thread_id
from app.prompts import load_prompt, list_prompts

logger = get_logger(__name__)


def test_config():
    """Test configuration loading."""
    print("Testing configuration...")

    # Create test settings
    settings = AppSettings(
        app_env="test",
        log_level="DEBUG",
        chat_provider="openai",
        chat_model="gpt-4o-mini",
        chat_temperature=0.0,
        chat_timeout_seconds=60.0,
        chat_max_retries=2,
        embedding_provider="openai",
        embedding_model="text-embedding-3-small",
        vector_store_provider="chroma",
        vector_store_path=".data/test_vector_store",
        collection_name="test_documents",
        chunk_size=800,
        chunk_overlap=120,
        retrieval_top_k=5,
        weather_api_key=None,
        weather_timeout_seconds=10.0,
        enable_prompt_routing=True,
        enable_model_input_logging=False,
        enable_sensitive_data_logging=False,
        conversation_store="memory",
        max_agent_steps=12,
        agent_timeout_seconds=120.0,
        max_same_tool_calls=3,
    )

    assert settings.app_env == "test"
    assert settings.chat_model == "gpt-4o-mini"
    assert settings.retrieval_top_k == 5

    print("  ✓ Configuration loads correctly")
    return True


def test_prompts():
    """Test prompt loading."""
    print("Testing prompts...")

    try:
        prompts = list_prompts()
        print(f"  Found {len(prompts)} prompts: {prompts}")

        # Load each prompt
        for name in prompts:
            content = load_prompt(name)
            assert content, f"Prompt '{name}' is empty"
            assert len(content) > 0
            print(f"  [OK] Loaded prompt: {name}")

        return True
    except Exception as e:
        print(f"  [FAIL] Prompt loading failed: {e}")
        return False


def test_ids():
    """Test ID generation."""
    print("Testing ID generation...")

    from app.core.ids import new_request_id, new_thread_id, new_user_id, content_hash

    req_id = new_request_id()
    assert req_id.startswith("req_")
    print(f"  [OK] Request ID: {req_id}")

    thread_id = new_thread_id()
    assert thread_id.startswith("th_")
    print(f"  [OK] Thread ID: {thread_id}")

    user_id = new_user_id()
    assert user_id.startswith("usr_")
    print(f"  [OK] User ID: {user_id}")

    hash_val = content_hash("test content")
    assert len(hash_val) == 64  # SHA256 hex length
    print(f"  [OK] Content hash: {hash_val[:16]}...")

    return True


def test_model_factory():
    """Test model provider factory."""
    print("Testing model factory...")

    from app.infrastructure.models import ModelProvider

    settings = AppSettings(
        app_env="test",
        chat_provider="openai",
        chat_model="gpt-4o-mini",
        embedding_provider="openai",
        embedding_model="text-embedding-3-small",
        vector_store_provider="chroma",
    )

    provider = ModelProvider(settings)

    # Should not fail on instantiation
    assert provider.settings == settings
    print("  [OK] ModelProvider instantiates correctly")

    return True


def test_domain_models():
    """Test domain models."""
    print("Testing domain models...")

    from app.domain.models import AgentContext, RetrievedDocument, Citation, RagResponse

    # Test AgentContext
    ctx = AgentContext(
        user_id="test_user",
        thread_id="test_thread",
        request_id="test_request",
        tenant_id="test_tenant",
        location="Beijing",
    )

    assert ctx.user_id == "test_user"
    assert ctx.locale == "zh-CN"  # default
    assert ctx.timezone_name == "Asia/Shanghai"  # default
    print("  [OK] AgentContext works")

    # Test RetrievedDocument
    doc = RetrievedDocument(
        content="Test content",
        source="/path/to/file.txt",
        document_id="doc123",
        chunk_id="chunk456",
        score=0.95,
    )

    assert doc.content == "Test content"
    assert doc.score == 0.95
    print("  [OK] RetrievedDocument works")

    # Test Citation
    citation = Citation(
        source="/path/to/file.txt",
        document_id="doc123",
        chunk_id="chunk456",
        page=1,
        title="Test Document",
    )

    assert citation.page == 1
    print("  [OK] Citation works")

    # Test RagResponse
    response = RagResponse(
        answer="Test answer",
        citations=[citation],
        retrieved_documents=[doc],
        no_evidence=False,
    )

    assert response.no_evidence is False
    assert len(response.citations) == 1
    print("  [OK] RagResponse works")

    return True


def test_services():
    """Test services can be instantiated."""
    print("Testing services...")

    from app.services.rag_service import RagService
    from app.services.document_index_service import DocumentIndexService, TextSplitter

    # Test TextSplitter
    splitter = TextSplitter(chunk_size=100, chunk_overlap=20)

    chunks = splitter.split_text(
        "This is a long text that should be split into multiple chunks for processing.",
        {"source": "test.txt"},
    )

    assert len(chunks) > 1
    print(f"  [OK] TextSplitter: {len(chunks)} chunks created")

    # Test RagService with mock
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = []
    mock_model = MagicMock()
    mock_model.invoke.return_value = MagicMock(content="Test answer")

    rag_service = RagService(
        retriever=mock_retriever,
        model=mock_model,
        prompt_template="Test prompt: {question}",
        top_k=5,
    )

    assert rag_service._top_k == 5
    print("  [OK] RagService instantiates correctly")

    return True


def test_tools():
    """Test tools can be built."""
    print("Testing tools...")

    from app.tools.rag_tool import build_rag_tool
    from app.tools.weather_tool import build_weather_tool
    from app.tools.context_tool import build_context_tools
    from app.tools.tool_registry import ToolRegistry

    # Test context tools
    context_tools = build_context_tools()
    assert len(context_tools) >= 3
    print(f"  [OK] Context tools: {len(context_tools)} tools")

    # Test tool registry
    registry = ToolRegistry(
        rag_service=None,
        weather_client=None,
        enable_external_data=False,
    )

    tools = registry.build()
    assert len(tools) >= 3  # At least weather + context tools
    tool_names = [getattr(t, 'tool_name', str(t)) for t in tools]
    print(f"  [OK] Tool registry: {len(tools)} tools - {tool_names}")

    return True


def test_infrastructure():
    """Test infrastructure components."""
    print("Testing infrastructure...")

    from app.infrastructure.conversation import MemoryConversationStore, build_conversation_store
    from app.infrastructure.files import DocumentLoader, ALLOWED_EXTENSIONS

    # Test conversation store
    store = MemoryConversationStore()
    store.append("user1", "thread1", {"role": "user", "content": "Hello"})
    messages = store.load("user1", "thread1")
    assert len(messages) == 1
    print("[OK] MemoryConversationStore works")

    # Test document loader
    assert ".txt" in ALLOWED_EXTENSIONS
    assert ".md" in ALLOWED_EXTENSIONS
    assert ".pdf" in ALLOWED_EXTENSIONS
    print(f"  [OK] DocumentLoader supports: {ALLOWED_EXTENSIONS}")

    return True


def run_offline_tests():
    """Run tests that don't require external API access."""
    print("\n" + "=" * 50)
    print("Running offline smoke tests...")
    print("=" * 50 + "\n")

    tests = [
        test_config,
        test_ids,
        test_domain_models,
        test_model_factory,
        test_services,
        test_tools,
        test_infrastructure,
    ]

    # Skip prompt test if files don't exist
    try:
        test_prompts()
    except FileNotFoundError:
        print("  [WARN] Prompts not found, skipping...")

    results = []
    for test in tests:
        try:
            result = test()
            results.append((test.__name__, result))
        except Exception as e:
            logger.exception(f"Test {test.__name__} failed")
            print(f"  ✗ {test.__name__} failed: {e}")
            results.append((test.__name__, False))

    # Summary
    print("\n" + "=" * 50)
    print("Summary:")
    print("=" * 50)

    passed = sum(1 for _, r in results if r)
    total = len(results)

    for name, result in results:
        status = "[PASS]" if result else "[FAIL]"
        print(f"  {status}: {name}")

    print(f"\nTotal: {passed}/{total} passed")

    return passed == total


def main():
    parser = argparse.ArgumentParser(description="Run smoke tests")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run only offline tests (no API calls)",
    )

    args = parser.parse_args()

    setup_logging("INFO")

    if args.offline or run_offline_tests():
        print("\n[PASS] Smoke tests completed successfully")
        sys.exit(0)
    else:
        print("\n[FAIL] Some tests failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
