import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import pandas as pd
import numpy as np
from vector_db import app, get_db

# Vi behöver mocka DB-instansen eller dess dataladdning
@pytest.fixture
def mock_db():
    # Skapa en mockad DB-klass
    db_mock = MagicMock()
    
    # Sätt upp initialt state
    db_mock.df = pd.DataFrame(columns=['chunk_id', 'text', 'embedding', 'embedding_magnitude'])
    
    # Definiera metoderna
    def add_chunk(chunk_data, vector):
        # Enkel in-memory implementation för testet
        new_row = chunk_data.copy()
        new_row['embedding'] = vector
        new_row['embedding_magnitude'] = np.linalg.norm(vector)
        # Lägg till i en lista som vi kan inspektera
        if not hasattr(db_mock, 'stored_chunks'):
            db_mock.stored_chunks = []
        db_mock.stored_chunks.append(new_row)
        return True

    def query(text, k):
        # Returnera fejkade resultat
        return [
            {"chunk_id": "1", "text": "Resultat 1", "similarity": 0.95},
            {"chunk_id": "2", "text": "Resultat 2", "similarity": 0.90}
        ]

    db_mock.add_chunk.side_effect = add_chunk
    db_mock.query.side_effect = query
    
    return db_mock

@pytest.fixture
def client(mock_db):
    # Dependency override för att injecta mock_db
    app.dependency_overrides[get_db] = lambda: mock_db
    return TestClient(app)

def test_add_chunk(client, mock_db):
    payload = {
        "chunk_id": "123",
        "text": "Detta är en test-chunk",
        "url": "http://example.com",
        "vector": [0.1, 0.2, 0.3]
    }
    
    response = client.post("/add_chunk", json=payload)
    assert response.status_code == 200
    assert response.json() == {"status": "success", "message": "Chunk added"}
    
    # Verifiera att db.add_chunk anropades
    mock_db.add_chunk.assert_called_once()
    args = mock_db.add_chunk.call_args
    assert args[0][0]['chunk_id'] == "123"
    assert args[0][1] == [0.1, 0.2, 0.3]

def test_query(client, mock_db):
    payload = {
        "query": "vad är räntan?",
        "k": 2
    }
    
    response = client.post("/query", json=payload)
    assert response.status_code == 200
    results = response.json()
    
    assert len(results) == 2
    assert results[0]['chunk_id'] == "1"
    
    mock_db.query.assert_called_once_with("vad är räntan?", 2)


