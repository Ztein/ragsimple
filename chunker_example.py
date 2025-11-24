#!/usr/bin/env python3
"""
Chunker Example - Sliding Window Implementation

This module provides a concrete implementation of the SlidingWindowChunker
strategy for processing documents from raw_files into chunks suitable for
RAG (Retrieval-Augmented Generation).

Purpose:
1. Serve as a backup solution if developers get stuck with their own implementation
2. Generate chunks for the chat_app vector database

Strategy: Sliding Window
- Simple, fixed-size chunks with overlap
- Guaranteed coverage of all content
- No dependency on document structure
"""

import json
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from bs4 import BeautifulSoup
from tqdm import tqdm

try:
    from pypdf import PdfReader
except ImportError:
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        PdfReader = None

# Constants (matching chunker.py)
CHUNK_SIZE = 1000
OVERLAP = 200
RAW_FILES_DIR = Path("raw_files")
INDEX_FILE = RAW_FILES_DIR / "index.jsonl"
OUTPUT_DIR = Path("data") / "chunks"
OUTPUT_FILE = OUTPUT_DIR / "chunks.jsonl"
MAX_FILES = 200


class SlidingWindowChunker:
    """
    Sliding Window Chunking Strategy
    
    Divides text into fixed-size chunks with overlap between consecutive chunks.
    This ensures no information is lost at chunk boundaries while maintaining
    consistent chunk sizes.
    
    Algorithm:
    1. Start at position 0
    2. Extract CHUNK_SIZE characters
    3. Create chunk with metadata
    4. Move forward by (CHUNK_SIZE - OVERLAP) characters
    5. Repeat until text is exhausted
    """
    
    def __init__(self, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP):
        """
        Initialize the chunker.
        
        Args:
            chunk_size: Maximum characters per chunk
            overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.step_size = chunk_size - overlap
    
    def chunk(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Chunk text using sliding window strategy.
        
        Args:
            text: The text content to chunk
            metadata: Metadata about the source document (url, title, etc.)
            
        Returns:
            List of chunk dictionaries following the schema:
            {
                "chunk_id": str,
                "text": str,
                "metadata": {
                    "source_url": str,
                    "source_title": str,
                    "strategy": "sliding_window",
                    "previous_chunk_id": Optional[str],
                    "next_chunk_id": Optional[str],
                    "token_count": int
                }
            }
        """
        if not text or len(text.strip()) == 0:
            return []
        
        # Clean up the text
        text = text.strip()
        
        chunks = []
        start = 0
        chunk_index = 0
        
        # Generate base ID from source URL
        source_url = metadata.get("source_url", "unknown")
        base_id = hashlib.md5(source_url.encode('utf-8')).hexdigest()[:12]
        
        # Generate all chunks
        while start < len(text):
            # Extract chunk text
            end = start + self.chunk_size
            chunk_text = text[start:end]
            
            # Skip if chunk is too small (less than 50 characters) and it's not the first chunk
            if len(chunk_text.strip()) < 50 and chunk_index > 0:
                break
            
            # Generate chunk ID
            chunk_id = f"chunk_{base_id}_{chunk_index}"
            
            # Create chunk object
            chunk = {
                "chunk_id": chunk_id,
                "text": chunk_text,
                "metadata": {
                    "source_url": metadata.get("source_url", ""),
                    "source_title": metadata.get("source_title", ""),
                    "strategy": "sliding_window",
                    "previous_chunk_id": f"chunk_{base_id}_{chunk_index - 1}" if chunk_index > 0 else None,
                    "next_chunk_id": None,  # Will be updated later
                    "token_count": len(chunk_text)
                }
            }
            
            chunks.append(chunk)
            
            # Update previous chunk's next_chunk_id
            if chunk_index > 0:
                chunks[chunk_index - 1]["metadata"]["next_chunk_id"] = chunk_id
            
            # Move to next position
            start += self.step_size
            chunk_index += 1
        
        return chunks


def extract_text_from_html(file_path: Path) -> tuple[str, str]:
    """
    Extract clean text content from HTML file, removing boilerplate.
    
    This function removes common boilerplate elements that don't contribute
    to the semantic content:
    - Scripts and styles
    - Navigation menus
    - Headers and footers
    - Sidebars
    - Cookie notices and similar
    
    Args:
        file_path: Path to HTML file
        
    Returns:
        Tuple of (title, cleaned_text)
    """
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            html_content = f.read()
        
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Extract title before removing elements
        title = ""
        if soup.title and soup.title.string:
            title = soup.title.string.strip()
        elif soup.find('h1'):
            title = soup.find('h1').get_text(strip=True)
        
        if not title:
            title = file_path.stem
        
        # Remove boilerplate elements
        # 1. Remove scripts and styles
        for element in soup(['script', 'style']):
            element.decompose()
        
        # 2. Remove explicit navigation elements
        for element in soup.find_all(['nav']):
            element.decompose()
        
        # 3. Remove headers and footers
        for element in soup.find_all(['header', 'footer']):
            element.decompose()
        
        # 4. Remove specific boilerplate elements (less aggressive approach)
        # Only remove elements with very specific class/id names
        for element in soup.find_all(id=lambda x: x and x.lower() in ['cookie-banner', 'cookie-notice', 'gdpr-notice']):
            element.decompose()
        
        # 5. Remove common ARIA navigation landmarks
        for element in soup.find_all(attrs={"role": ["navigation", "banner"]}):
            element.decompose()
        
        # Extract main content
        # Prefer main content area if available
        main_content = soup.find('main') or soup.find('article') or soup.find('body')
        
        if main_content:
            text = main_content.get_text(separator=' ', strip=True)
        else:
            text = soup.get_text(separator=' ', strip=True)
        
        # Clean up excessive whitespace
        text = ' '.join(text.split())
        
        return title, text
        
    except Exception as e:
        print(f"Error extracting text from HTML {file_path}: {e}")
        return file_path.stem, ""


def extract_text_from_pdf(file_path: Path) -> tuple[str, str]:
    """
    Extract text content from PDF file.
    
    Args:
        file_path: Path to PDF file
        
    Returns:
        Tuple of (title, text_content)
    """
    if PdfReader is None:
        print(f"Warning: pypdf/PyPDF2 not available, skipping PDF {file_path}")
        return file_path.stem, ""
    
    try:
        reader = PdfReader(str(file_path))
        
        # Try to get title from metadata
        title = file_path.stem
        if reader.metadata:
            if '/Title' in reader.metadata and reader.metadata['/Title']:
                title = str(reader.metadata['/Title']).strip()
        
        # Extract text from all pages
        text_parts = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
        
        text = ' '.join(text_parts)
        
        # Clean up excessive whitespace
        text = ' '.join(text.split())
        
        return title, text
        
    except Exception as e:
        print(f"Error extracting text from PDF {file_path}: {e}")
        return file_path.stem, ""


def process_file(file_info: Dict[str, Any], chunker: SlidingWindowChunker) -> List[Dict[str, Any]]:
    """
    Process a single file and generate chunks.
    
    Args:
        file_info: File metadata from index.jsonl
        chunker: SlidingWindowChunker instance
        
    Returns:
        List of chunks generated from the file
    """
    file_path_str = file_info.get("file_path", "")
    
    # Handle both Windows and Unix path separators
    file_path_str = file_path_str.replace("\\", "/")
    file_path = Path(file_path_str)
    
    # Check if file exists
    if not file_path.exists():
        # Try relative to raw_files directory
        file_path = RAW_FILES_DIR / file_path.name
        if not file_path.exists():
            return []
    
    # Determine file type
    content_type = file_info.get("content_type", "").lower()
    is_pdf = "pdf" in content_type or file_path.suffix.lower() == ".pdf"
    is_html = "html" in content_type or file_path.suffix.lower() in [".html", ".htm"]
    
    # Extract text based on file type
    title = ""
    text = ""
    
    if is_html:
        title, text = extract_text_from_html(file_path)
    elif is_pdf:
        title, text = extract_text_from_pdf(file_path)
    else:
        # Skip other file types
        return []
    
    # Skip if no text extracted
    if not text or len(text.strip()) < 100:
        return []
    
    # Prepare metadata
    metadata = {
        "source_url": file_info.get("url", ""),
        "source_title": title
    }
    
    # Generate chunks
    chunks = chunker.chunk(text, metadata)
    
    return chunks


def load_existing_urls(output_file: Path) -> set:
    """
    Load already processed URLs for idempotency.
    
    Args:
        output_file: Path to existing chunks file
        
    Returns:
        Set of URLs that have already been processed
    """
    existing_urls = set()
    
    if output_file.exists():
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        chunk = json.loads(line)
                        url = chunk.get("metadata", {}).get("source_url")
                        if url:
                            existing_urls.add(url)
        except Exception as e:
            print(f"Warning: Could not read existing chunks file: {e}")
    
    return existing_urls


def main():
    """
    Main processing function.
    
    Reads files from raw_files/index.jsonl, processes up to MAX_FILES files,
    generates chunks using sliding window strategy, and saves to data/chunks/chunks.jsonl
    """
    print("=" * 60)
    print("Chunker Example - Sliding Window Strategy")
    print("=" * 60)
    print(f"Chunk size: {CHUNK_SIZE} characters")
    print(f"Overlap: {OVERLAP} characters")
    print(f"Max files to process: {MAX_FILES}")
    print(f"Output: {OUTPUT_FILE}")
    print("=" * 60)
    
    # Check if index file exists
    if not INDEX_FILE.exists():
        print(f"Error: Index file not found: {INDEX_FILE}")
        print("Please run the scraper first to generate raw files.")
        return
    
    # Create output directory if needed
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Initialize chunker
    chunker = SlidingWindowChunker(chunk_size=CHUNK_SIZE, overlap=OVERLAP)
    
    # Load existing URLs for idempotency
    existing_urls = load_existing_urls(OUTPUT_FILE)
    if existing_urls:
        print(f"Found {len(existing_urls)} already processed URLs (idempotency check)")
    
    # Read index file
    file_entries = []
    try:
        with open(INDEX_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    entry = json.loads(line)
                    file_entries.append(entry)
    except Exception as e:
        print(f"Error reading index file: {e}")
        return
    
    print(f"Found {len(file_entries)} files in index")
    
    # Limit to MAX_FILES
    file_entries = file_entries[:MAX_FILES]
    print(f"Processing first {len(file_entries)} files...")
    print()
    
    # Process files
    total_chunks = 0
    processed_files = 0
    skipped_files = 0
    error_count = 0
    
    # Open output file in append mode
    with open(OUTPUT_FILE, 'a', encoding='utf-8') as out_f:
        for file_info in tqdm(file_entries, desc="Processing files", unit="file"):
            url = file_info.get("url", "")
            
            # Skip if already processed
            if url in existing_urls:
                skipped_files += 1
                continue
            
            # Process file
            chunks = process_file(file_info, chunker)
            
            if chunks:
                # Write chunks to file
                for chunk in chunks:
                    out_f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                
                total_chunks += len(chunks)
                processed_files += 1
            else:
                error_count += 1
    
    # Print summary
    print()
    print("=" * 60)
    print("Processing Complete!")
    print("=" * 60)
    print(f"Files processed: {processed_files}")
    print(f"Files skipped (already processed): {skipped_files}")
    print(f"Files with errors/too short: {error_count}")
    print(f"Total chunks generated: {total_chunks}")
    print(f"Average chunks per file: {total_chunks / processed_files if processed_files > 0 else 0:.1f}")
    print(f"Output saved to: {OUTPUT_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    main()

