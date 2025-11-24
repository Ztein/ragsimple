import pytest
from unittest.mock import patch, Mock
import pandas as pd
from search_similar import search_via_api

def test_search_via_api_success():
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = [
        {"chunk_id": "1", "text": "Svar 1", "similarity": 0.9},
        {"chunk_id": "2", "text": "Svar 2", "similarity": 0.8}
    ]
    
    with patch('requests.post', return_value=mock_response) as mock_post:
        results = search_via_api("test query", k=2)
        
        assert len(results) == 2
        assert results[0]['text'] == "Svar 1"
        
        mock_post.assert_called_once()
        assert mock_post.call_args[1]['json']['query'] == "test query"

def test_search_via_api_connection_error():
    with patch('requests.post', side_effect=Exception("Connection refused")):
        # Bör hantera felet snyggt eller kasta vidare?
        # Vi låter den kasta vidare eller returnera tom lista beroende på design.
        # Låt oss säga att den ska kasta så main kan fånga.
        with pytest.raises(Exception):
            search_via_api("fail", k=1)


