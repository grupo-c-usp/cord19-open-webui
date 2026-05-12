import pytest
from unittest.mock import MagicMock, patch
from app.pipelines.databricks_rag import Pipeline
from langchain_core.messages import AIMessage
from langchain_core.documents import Document

@pytest.fixture
def pipeline():
    # Patch load_dotenv to avoid loading actual .env during tests
    with patch("app.pipelines.databricks_rag.load_dotenv"):
        p = Pipeline()
        # Set dummy valves for testing
        p.valves.DATABRICKS_HOST = "https://test.databricks.com"
        p.valves.DATABRICKS_CLIENT_ID = "test-id"
        p.valves.DATABRICKS_CLIENT_SECRET = "test-secret"
        p.valves.DATABRICKS_INDEX = "test.catalog.index"
        return p

def test_initialize_clients_success(pipeline):
    with patch("app.pipelines.databricks_rag.WorkspaceClient") as mock_ws, \
         patch("app.pipelines.databricks_rag.OllamaEmbeddings") as mock_emb, \
         patch("app.pipelines.databricks_rag.DatabricksVectorSearch") as mock_vs:
        
        mock_ws.return_value.current_user.me.return_value = MagicMock()
        
        success = pipeline.initialize_clients()
        
        assert success is True
        mock_ws.assert_called_once()
        mock_vs.assert_called_once()

def test_initialize_clients_fail_auth(pipeline):
    with patch("app.pipelines.databricks_rag.WorkspaceClient") as mock_ws:
        mock_ws.return_value.current_user.me.side_effect = Exception("Auth failed")
        
        success = pipeline.initialize_clients()
        
        assert success is False
        assert pipeline.ws_client is None

def test_query_vector_search_success(pipeline):
    pipeline.vector_store = MagicMock()
    
    mock_doc = Document(
        page_content="Test content",
        metadata={
            "paper_br": "Test Title",
            "authors": "Author A",
            "journal_name": "Journal J",
            "dt_publicacao": "2024",
            "doi": "10.123/test"
        }
    )
    pipeline.vector_store.similarity_search.return_value = [mock_doc]
    
    result = pipeline.query_vector_search("test query")
    
    assert "[Source 1]" in result
    assert "Title: Test Title" in result
    assert "Content: Test content" in result
    pipeline.vector_store.similarity_search.assert_called_once()

def test_summarize_history(pipeline):
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "how are you?"},
        {"role": "assistant", "content": "I am fine"},
    ]
    
    with patch("app.pipelines.databricks_rag.ChatOllama") as mock_chat:
        mock_llm = mock_chat.return_value
        # Mocking the chain behavior: prompt | llm | StrOutputParser()
        # In the implementation, it's chain.invoke(...)
        # We need to mock the sequence. For simplicity, we can mock the final invoke if we mock the chain or just mock the llm if we know how it's used.
        # However, it uses LC expression: chain = prompt | llm | StrOutputParser()
        # A simpler way to test this without deep LC mocking is to mock the whole chain or the result of chain.invoke
        
        with patch("app.pipelines.databricks_rag.ChatPromptTemplate.from_template") as mock_prompt:
            mock_chain = MagicMock()
            mock_prompt.return_value.__or__.return_value.__or__.return_value = mock_chain
            mock_chain.invoke.return_value = "This is a summary."
            
            summary = pipeline.summarize_history(messages)
            
            assert summary == "This is a summary."

def test_optimize_query(pipeline):
    with patch("app.pipelines.databricks_rag.ChatOllama") as mock_chat:
        with patch("app.pipelines.databricks_rag.ChatPromptTemplate.from_messages") as mock_prompt:
            mock_chain = MagicMock()
            mock_prompt.return_value.__or__.return_value.__or__.return_value = mock_chain
            mock_chain.invoke.return_value = "optimized query"
            
            result = pipeline.optimize_query("user message", [])
            
            assert result == "optimized query"

def test_pipe_execution(pipeline):
    # Mock internal methods to isolate pipe
    pipeline.optimize_query = MagicMock(return_value="optimized")
    pipeline.query_vector_search = MagicMock(return_value="context")
    pipeline.summarize_history = MagicMock(return_value="summary")
    
    with patch("app.pipelines.databricks_rag.ChatOllama") as mock_chat:
        mock_llm = mock_chat.return_value
        mock_llm.invoke.return_value = AIMessage(content="Final Answer")
        
        result = pipeline.pipe("hi", [], {"stream": False})
        
        assert result == "Final Answer"
        pipeline.optimize_query.assert_called_once()
        pipeline.query_vector_search.assert_called_once()
        pipeline.summarize_history.assert_called_once()
