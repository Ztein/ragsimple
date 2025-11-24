import json
import tempfile
import pytest
import sys
import os
import hashlib
from pathlib import Path

# Add parent directory to path to allow importing from root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from chunk_viewer_utils import (
    load_chunks, 
    filter_chunks, 
    calculate_stats, 
    group_chunks_by_document, 
    get_local_file_path, 
    list_chunk_files,
    get_document_label,
    filter_documents
)

@pytest.fixture
def sample_chunks():
    return [
        {
            "chunk_id": "1",
            "text": "This is the first chunk.",
            "original_text": "Original text 1",
            "url": "http://example.com/1.html",
            "source_title": "Source 1",
            "section_title": "Section 1",
            "token_count": 10,
            "strategy": "strategy_a"
        },
        {
            "chunk_id": "2",
            "text": "Another chunk here.",
            "original_text": "Original text 2",
            "url": "http://example.com/2",
            "source_title": "",
            "section_title": "Section 2",
            "token_count": 20,
            "strategy": "strategy_b"
        },
        {
            "chunk_id": "3",
            "text": "Third chunk text.",
            "original_text": "Original text 3",
            "url": "http://example.com/3/my-doc",
            "source_title": None,
            "section_title": "Section 3",
            "token_count": 15,
            "strategy": "strategy_a"
        },
        {
            "chunk_id": "4",
            "text": "Another chunk for Source 1.",
            "original_text": "Original text 4",
            "url": "http://example.com/1.html",
            "source_title": "Source 1",
            "section_title": "Section 1.1",
            "token_count": 12,
            "strategy": "strategy_a"
        }
    ]

def test_load_chunks_jsonl(sample_chunks):
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False, encoding='utf-8') as f:
        for chunk in sample_chunks:
            f.write(json.dumps(chunk) + '\n')
        tmp_path = f.name

    try:
        loaded = load_chunks(tmp_path)
        assert len(loaded) == 4
        assert loaded[0]['chunk_id'] == "1"
    finally:
        Path(tmp_path).unlink()

def test_load_chunks_json_array(sample_chunks):
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
        json.dump(sample_chunks, f)
        tmp_path = f.name

    try:
        loaded = load_chunks(tmp_path)
        assert len(loaded) == 4
        assert loaded[0]['chunk_id'] == "1"
    finally:
        Path(tmp_path).unlink()

def test_list_chunk_files():
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir)
        (path / "test1.json").touch()
        (path / "test2.jsonl").touch()
        (path / "ignore.txt").touch()
        
        files = list_chunk_files(path)
        
        assert len(files) == 2
        assert any(f.name == "test1.json" for f in files)
        assert any(f.name == "test2.jsonl" for f in files)
        assert not any(f.name == "ignore.txt" for f in files)

def test_group_chunks_by_document(sample_chunks):
    grouped = group_chunks_by_document(sample_chunks)
    assert len(grouped) == 3  # Source 1, Source 2, Source 3
    
    doc1 = grouped["http://example.com/1.html"]
    assert doc1["source_title"] == "Source 1"
    assert len(doc1["chunks"]) == 2
    assert doc1["total_tokens"] == 10 + 12
    assert "strategy_a" in doc1["strategies_used"]

    doc2 = grouped["http://example.com/2"]
    assert len(doc2["chunks"]) == 1

def test_get_local_file_path():
    with tempfile.TemporaryDirectory() as tmp_dir:
        raw_files = Path(tmp_dir)
        url = "http://example.com/test"
        file_hash = hashlib.md5(url.encode('utf-8')).hexdigest()
        
        # Create dummy html file
        (raw_files / f"{file_hash}.html").touch()
        
        path = get_local_file_path(url, raw_files)
        assert path is not None
        assert path.name == f"{file_hash}.html"
        
        # Test non-existent
        path_none = get_local_file_path("http://other.com", raw_files)
        assert path_none is None

def test_filter_chunks_strategy(sample_chunks):
    filtered = filter_chunks(sample_chunks, strategy="strategy_a")
    assert len(filtered) == 3
    assert all(c['strategy'] == "strategy_a" for c in filtered)

def test_filter_chunks_search(sample_chunks):
    filtered = filter_chunks(sample_chunks, search_text="Another")
    assert len(filtered) == 2 # chunk 2 and 4
    
def test_calculate_stats(sample_chunks):
    stats = calculate_stats(sample_chunks)
    assert stats['total_chunks'] == 4
    assert stats['unique_strategies'] == 2

def test_get_document_label(sample_chunks):
    grouped = group_chunks_by_document(sample_chunks)
    
    # Case 1: Has title
    doc1 = grouped["http://example.com/1.html"]
    assert get_document_label(doc1) == "Source 1 (2 chunks)"
    
    # Case 2: Empty title, has URL with filename-like end
    doc2 = grouped["http://example.com/2"]
    # URL split on / gives '2'
    assert get_document_label(doc2) == "2 (1 chunks)"
    
    # Case 3: None title, has URL with path
    doc3 = grouped["http://example.com/3/my-doc"]
    assert get_document_label(doc3) == "my-doc (1 chunks)"

def test_filter_documents(sample_chunks):
    grouped = group_chunks_by_document(sample_chunks)
    
    # Filter by title
    filtered = filter_documents(grouped, "Source 1")
    assert len(filtered) == 1
    assert "http://example.com/1.html" in filtered
    
    # Filter by URL part
    filtered_url = filter_documents(grouped, "my-doc")
    assert len(filtered_url) == 1
    assert "http://example.com/3/my-doc" in filtered_url
    
    # Filter case insensitive
    filtered_case = filter_documents(grouped, "source 1")
    assert len(filtered_case) == 1
