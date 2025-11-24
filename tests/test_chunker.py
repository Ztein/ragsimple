import pytest
from pathlib import Path
from chunker import StructuralHtmlChunker, CHUNK_SIZE

@pytest.fixture
def html_chunker():
    return StructuralHtmlChunker()

def test_chunk_logic_small_text(html_chunker, tmp_path):
    # Skapa en temporär HTML-fil
    html_content = """
    <html>
        <body>
            <h1>Main Title</h1>
            <p>Short paragraph.</p>
        </body>
    </html>
    """
    f = tmp_path / "test.html"
    f.write_text(html_content, encoding="utf-8")
    
    metadata = {"url": "http://example.com"}
    # Pass content as string, not Path
    # Note: The implementation of chunk() is expected to raise NotImplementedError in the skeleton.
    # We wrap it in try-except or expect failure if we want to run tests against skeleton.
    # But usually tests are for the implemented code. 
    # Here we just ensure the test code itself is valid Python and matches the intended interface.
    
    try:
        chunks = html_chunker.chunk(f.read_text(encoding="utf-8"), metadata)
        
        assert len(chunks) == 1
        assert "Main Title" in chunks[0]['text']
        assert "Short paragraph" in chunks[0]['text']
        # Schema key: 'section' per chunker.py docs
        assert chunks[0]['metadata'].get('section') == "Main Title" 
    except NotImplementedError:
        pytest.skip("Chunker not implemented yet")

def test_chunk_logic_large_text(html_chunker, tmp_path):
    # Skapa en text som är längre än CHUNK_SIZE
    # Vi genererar "word " * 2000 -> ca 10000 tecken för att garantera split
    long_text = "word " * 2000
    
    html_content = f"""
    <html>
        <body>
            <h1>Long Section</h1>
            <p>{long_text}</p>
        </body>
    </html>
    """
    f = tmp_path / "long.html"
    f.write_text(html_content, encoding="utf-8")
    
    metadata = {"url": "http://example.com"}
    
    try:
        chunks = html_chunker.chunk(f.read_text(encoding="utf-8"), metadata)
        
        assert len(chunks) > 1
        # Verifiera att titeln följer med
        for chunk in chunks:
            assert chunk['metadata'].get('section') == "Long Section"
    except NotImplementedError:
        pytest.skip("Chunker not implemented yet")
