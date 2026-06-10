import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.main import app

@pytest.fixture
def client():
    """Provides a FastAPI test client instance."""
    return TestClient(app)

@pytest.fixture
def mock_llm():
    """Patches run_completion to simulate LLM responses without calling real APIs."""
    with patch("app.services.graph.run_completion") as mock:
        yield mock
