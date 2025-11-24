import json
import pandas as pd
import hashlib
from typing import List, Dict, Any, Optional
from pathlib import Path

def load_chunks(file_path_or_buffer) -> List[Dict[str, Any]]:
    """
    Load chunks from a JSONL file or a JSON array file.
    Can handle both file paths (str/Path) and file-like objects (BytesIO/StringIO).
    """
    chunks = []
    
    # Check if it's a path or a file-like object
    is_path = isinstance(file_path_or_buffer, (str, Path))
    
    if is_path:
        path = Path(file_path_or_buffer)
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
    else:
        # Assume it's a file-like object from Streamlit uploader
        # Streamlit UploadedFile object has .read() which returns bytes, or we can use it as text if we decode
        # But usually we can just read it.
        content = file_path_or_buffer.read()
        if isinstance(content, bytes):
            content = content.decode('utf-8')

    content = content.strip()
    if not content:
        return []

    # Try parsing as JSON array first
    try:
        chunks = json.loads(content)
        if isinstance(chunks, list):
            return chunks
    except json.JSONDecodeError:
        pass
        
    # If not JSON array, try JSONL
    try:
        chunks = [json.loads(line) for line in content.splitlines() if line.strip()]
        return chunks
    except json.JSONDecodeError:
        pass

    # If both fail, return empty
    return []

def list_chunk_files(directory: Path) -> List[Path]:
    """
    List all .json and .jsonl files in the given directory.
    """
    if not directory.exists():
        return []
        
    files = []
    for ext in ['*.json', '*.jsonl']:
        files.extend(directory.glob(ext))
        
    return sorted(files)

def group_chunks_by_document(chunks: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Group chunks by document (using URL as key).
    Returns a dictionary where keys are URLs and values are document objects containing chunks and metadata.
    """
    documents = {}
    
    for chunk in chunks:
        url = chunk.get('url', 'unknown')
        if url not in documents:
            documents[url] = {
                "url": url,
                "source_title": chunk.get('source_title', ''),
                "chunks": [],
                "strategies_used": set(),
                "total_tokens": 0,
                "chunk_count": 0
            }
        
        doc = documents[url]
        doc["chunks"].append(chunk)
        doc["strategies_used"].add(chunk.get('strategy', 'unknown'))
        doc["total_tokens"] += chunk.get('token_count', 0)
        doc["chunk_count"] += 1
        
    # Convert sets to lists for easier handling/serialization
    for doc in documents.values():
        doc["strategies_used"] = sorted(list(doc["strategies_used"]))
        
    return documents

def get_document_label(doc: Dict[str, Any]) -> str:
    """
    Get a readable label for a document.
    Fallbacks: source_title -> URL filename -> URL -> 'Unknown Document'
    """
    title = doc.get('source_title')
    
    if not title or not str(title).strip() or title == 'Unknown Title':
        # Fallback to URL filename or full URL
        url = doc.get('url', '')
        if url and url != 'unknown':
             # Try to get last part of URL
             # e.g. http://example.com/foo/bar.html -> bar.html
             # e.g. http://example.com/foo/ -> foo
             try:
                 path_part = url.split('?')[0].rstrip('/')
                 name = path_part.split('/')[-1]
                 if name:
                     title = name
                 else:
                     title = url
             except:
                 title = url
        else:
            title = "Unknown Document"
            
    return f"{title} ({doc.get('chunk_count', 0)} chunks)"

def filter_documents(
    documents: Dict[str, Dict[str, Any]],
    search_query: str
) -> Dict[str, Dict[str, Any]]:
    """
    Filter documents by title or URL.
    """
    if not search_query:
        return documents
        
    query = search_query.lower()
    filtered = {}
    
    for url, doc in documents.items():
        title = str(doc.get('source_title', '')).lower()
        url_str = str(doc.get('url', '')).lower()
        
        if query in title or query in url_str:
            filtered[url] = doc
            
    return filtered

def get_local_file_path(url: str, raw_files_dir: Path) -> Optional[Path]:
    """
    Try to find the local file for a given URL in the raw_files directory.
    Assumes the filename is MD5(url).extension (html or pdf).
    """
    if not url or url == 'unknown':
        return None
        
    file_hash = hashlib.md5(url.encode('utf-8')).hexdigest()
    
    # Check for common extensions
    for ext in ['.html', '.pdf', '.txt', '.md']:
        path = raw_files_dir / f"{file_hash}{ext}"
        if path.exists():
            return path
            
    return None

def filter_chunks(
    chunks: List[Dict[str, Any]],
    strategy: Optional[str] = None,
    search_text: Optional[str] = None,
    min_tokens: Optional[int] = None,
    max_tokens: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Filter chunks based on criteria.
    """
    filtered = chunks
    
    if strategy:
        filtered = [c for c in filtered if c.get('strategy') == strategy]
        
    if search_text:
        query = search_text.lower()
        filtered = [
            c for c in filtered 
            if query in c.get('text', '').lower() or query in c.get('original_text', '').lower()
        ]
        
    if min_tokens is not None:
        filtered = [c for c in filtered if c.get('token_count', 0) >= min_tokens]
        
    if max_tokens is not None:
        filtered = [c for c in filtered if c.get('token_count', 0) <= max_tokens]
        
    return filtered

def calculate_stats(chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Calculate basic statistics for a list of chunks.
    """
    if not chunks:
        return {
            "total_chunks": 0,
            "unique_strategies": 0,
            "total_tokens": 0
        }
        
    df = pd.DataFrame(chunks)
    
    stats = {
        "total_chunks": len(chunks),
        "unique_strategies": df['strategy'].nunique() if 'strategy' in df.columns else 0,
        "total_tokens": int(df['token_count'].sum()) if 'token_count' in df.columns else 0
    }
    
    return stats
