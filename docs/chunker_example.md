# chunker_example.py - Sliding Window Chunker Implementation

## Overview

`chunker_example.py` provides a complete, working implementation of the sliding window chunking strategy for processing documents from the RAG pipeline. This serves as both a reference implementation and a practical tool for generating chunks.

## Purpose

1. **Backup solution**: If developers get stuck implementing their own chunker, they can reference or use this implementation
2. **Data generation**: Generate chunks for populating the vector database to test the chat application

## Features

### Sliding Window Chunking
- Fixed-size chunks (1000 characters by default)
- Configurable overlap (200 characters by default)
- Guaranteed coverage of all content
- No dependency on document structure

### Text Extraction
- **HTML files**: BeautifulSoup-based extraction with intelligent boilerplate removal
  - Removes scripts, styles, navigation, headers, footers
  - Preserves main content area
  - Extracts document title
- **PDF files**: pypdf-based text extraction
  - Multi-page support
  - Metadata extraction

### Boilerplate Removal
The implementation removes common boilerplate elements from HTML:
- Script and style tags
- Navigation elements (nav tags)
- Header and footer elements
- Cookie notices and GDPR banners
- ARIA navigation landmarks

This ensures chunks contain only semantic content, not UI elements or repeated navigation.

### Output Format
Chunks follow the schema defined in chunker.py:
```json
{
  "chunk_id": "chunk_abc123_0",
  "text": "...",
  "metadata": {
    "source_url": "https://...",
    "source_title": "...",
    "strategy": "sliding_window",
    "previous_chunk_id": null,
    "next_chunk_id": "chunk_abc123_1",
    "token_count": 1000
  }
}
```

## Usage

### Basic Usage
```bash
python chunker_example.py
```

This will:
1. Read files from `raw_files/index.jsonl`
2. Process the first 200 files
3. Generate chunks using sliding window strategy
4. Save to `data/chunks/chunks.jsonl`

### Configuration
Edit constants at the top of the file:
```python
CHUNK_SIZE = 1000      # Maximum characters per chunk
OVERLAP = 200          # Characters to overlap between chunks
MAX_FILES = 200        # Maximum files to process
```

### Idempotency
The script checks for already-processed URLs and skips them, allowing safe re-runs without duplicating data.

## Testing

Run tests with:
```bash
pytest tests/test_chunker_example.py -v
```

Test coverage includes:
- Sliding window algorithm correctness
- Chunk schema validation
- Chunk linking (previous/next IDs)
- HTML text extraction and boilerplate removal
- PDF text extraction
- File processing logic
- Idempotency checks

## Output

After processing, you'll see a summary:
```
Files processed: 200
Files skipped (already processed): 0
Files with errors/too short: 0
Total chunks generated: 698
Average chunks per file: 3.5
Output saved to: data/chunks/chunks.jsonl
```

## Implementation Details

### SlidingWindowChunker Class
The main chunking class implements:
- Fixed-size window sliding across text
- Overlap management
- Chunk ID generation using MD5 hash of source URL
- Metadata population
- Chunk linking (previous/next references)

### Edge Cases Handled
- Empty or whitespace-only text
- Very short documents (< 100 characters skipped)
- Missing files
- Encoding errors (uses 'ignore' mode)
- Both Windows and Unix path separators in index.jsonl

## Dependencies

- beautifulsoup4: HTML parsing
- pypdf or PyPDF2: PDF text extraction
- tqdm: Progress bar
- pathlib, json, hashlib: Standard library

All dependencies are listed in requirements.txt.

## See Also

- `chunker.py`: Template file with strategy descriptions
- `docs/chunkare_req.md`: Original requirements for chunking strategies
- `tests/test_chunker_example.py`: Comprehensive test suite

