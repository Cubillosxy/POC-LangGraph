import json

def test_health_endpoint(client):
    """Verifies that the API health check is responding."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_successful_analysis(client, mock_llm):
    """
    Tests the ideal path where the primary LLM succeeds immediately
    and returns correct JSON conforming to the Pydantic schema.
    """
    mock_data = {
        "sentiment": "NEGATIVE",
        "category": "Billing",
        "urgency": "HIGH",
        "key_points": ["Charged twice for subscription", "Wants immediate refund"],
        "suggested_reply": "Dear Customer, we apologize for the billing issue and have processed your refund."
    }
    
    # Mock LLM to return valid JSON matching schema
    mock_llm.return_value = json.dumps(mock_data)

    response = client.post("/analyze", json={"text": "I was double charged! Give me my refund now!"})
    
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["sentiment"] == "NEGATIVE"
    assert data["category"] == "Billing"
    assert data["urgency"] == "HIGH"
    assert data["key_points"] == ["Charged twice for subscription", "Wants immediate refund"]
    assert data["suggested_reply"].startswith("Dear Customer")
    assert data["retry_count"] == 0
    assert data["validation_errors"] is None
    
    # Assert LLM was called exactly once
    assert mock_llm.call_count == 1

def test_fallback_repair_flow(client, mock_llm):
    """
    Tests the self-healing workflow. The first LLM response is malformed.
    The validation fails, triggers the repair node, and the second
    repaired response is valid.
    """
    mock_success_data = {
        "sentiment": "POSITIVE",
        "category": "General",
        "urgency": "LOW",
        "key_points": ["User loved the widget quality"],
        "suggested_reply": "Thanks for your kind words! We appreciate your support."
    }

    # Setup mock: 1st call returns bad data (e.g. plain text instead of JSON), 2nd call returns valid JSON
    mock_llm.side_effect = [
        "This is not JSON text!", 
        json.dumps(mock_success_data)
    ]

    response = client.post("/analyze", json={"text": "I really love the high quality of your widgets!"})
    
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["sentiment"] == "POSITIVE"
    assert data["retry_count"] == 1
    assert data["validation_errors"] is None
    
    # Assert LLM was called exactly twice (original attempt + 1 repair attempt)
    assert mock_llm.call_count == 2

def test_execution_failure_after_retries(client, mock_llm):
    """
    Tests the failure path where both the initial and repair attempts fail to return
    proper JSON structure, exceeding max retry count.
    """
    # Both attempts return malformed data
    mock_llm.side_effect = [
        "Broken text response",
        "Still not structured JSON"
    ]

    response = client.post("/analyze", json={"text": "Hello world!"})
    
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is False
    assert data["retry_count"] == 2
    assert len(data["validation_errors"]) >= 2
    assert "reconciled" not in data or data["sentiment"] is None
    
    assert mock_llm.call_count == 2
