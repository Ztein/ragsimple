import streamlit as st
import streamlit.components.v1 as components
from pathlib import Path
import base64
from bs4 import BeautifulSoup
import html
import re

from chunk_viewer_utils import (
    load_chunks, 
    group_chunks_by_document, 
    get_local_file_path,
    filter_chunks,
    list_chunk_files,
    get_document_label,
    filter_documents
)

# Page config
st.set_page_config(
    page_title="RAG Chunk Viewer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

def highlight_text_in_html(html_content: str, chunks: list) -> str:
    """
    Best-effort highlighting of chunks in HTML.
    """
    if not html_content:
        return ""
        
    soup = BeautifulSoup(html_content, 'html.parser')
    
    # Add some basic CSS for our markers
    style_tag = soup.new_tag("style")
    style_tag.string = """
    .chunk-marker {
        background-color: #ffeb3b;
        border: 1px solid #fbc02d;
        border-radius: 4px;
        padding: 0 4px;
        margin-left: 5px;
        font-size: 0.8em;
        cursor: help;
        vertical-align: middle;
    }
    .chunk-marker:hover {
        background-color: #ff9800;
    }
    """
    if soup.head:
        soup.head.append(style_tag)
    else:
        # If no head, prepend to body or just at start
        pass 

    for i, chunk in enumerate(chunks):
        # We use a simple index-based marker or ID if available
        label = f"C{i+1}"
        
        # Strategy 1: If we have structural chunker, we have headers.
        if chunk.get('strategy') == 'structural_html' and 'section_title' in chunk:
            header = chunk['section_title']
            if header:
                # Find header tag with this text
                # We look for exact text match in headers
                found = soup.find(lambda tag: tag.name in ['h1', 'h2', 'h3'] and header in tag.get_text())
                if found:
                    # Check if we already marked this header (multiple chunks might share a header)
                    if not found.find("span", class_="chunk-marker", string=label):
                        marker = soup.new_tag("span", attrs={"class": "chunk-marker"})
                        marker.string = label
                        marker['title'] = f"Chunk ID: {chunk.get('chunk_id')}\nStrategy: {chunk.get('strategy')}"
                        found.append(marker)
    
    return str(soup)

def render_document_viewer(doc: dict, raw_files_dir: Path):
    """
    Render the document viewer area.
    """
    st.subheader(f"📄 {doc.get('source_title', 'Document')}")
    st.caption(f"URL: {doc.get('url')}")
    
    local_path = get_local_file_path(doc['url'], raw_files_dir)
    
    if not local_path:
        st.warning("Original file not found in raw_files directory.")
        return

    # Determine file type
    file_type = local_path.suffix.lower()
    
    if file_type == '.html':
        try:
            with open(local_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Apply highlighting 
            content_with_highlights = highlight_text_in_html(content, doc['chunks'])
            
            # Render HTML
            components.html(content_with_highlights, height=600, scrolling=True)
            
        except Exception as e:
            st.error(f"Error reading HTML file: {e}")
            
    elif file_type == '.pdf':
        st.info("PDF Rendering not fully implemented. Showing file info.")
        st.text(f"File path: {local_path}")
        
    else:
        # Fallback for text
        try:
            with open(local_path, 'r', encoding='utf-8') as f:
                content = f.read()
            st.text_area("File Content", content, height=400)
        except:
            st.error("Could not read file.")

def render_chunk_explorer(doc: dict):
    """
    Render the chunk explorer area (bottom half).
    """
    st.markdown("---")
    st.header("Chunk Explorer")
    
    chunks = doc.get('chunks', [])
    
    if not chunks:
        st.info("No chunks for this document.")
        return

    # Tabs
    tab_list, tab_compare, tab_stats = st.tabs(["📇 Chunk List", "⚖️ Compare", "📊 Statistics"])
    
    with tab_list:
        # Controls
        col_filter, col_search = st.columns([1, 2])
        with col_filter:
            strategies = sorted(list(set(c.get('strategy', 'unknown') for c in chunks)))
            selected_strat = st.selectbox("Filter by Strategy", ["All"] + strategies, key="strat_filter")
        
        with col_search:
            search_term = st.text_input("Search within chunks", key="chunk_search")
            
        # Filter
        filtered = filter_chunks(chunks, 
                               strategy=selected_strat if selected_strat != "All" else None,
                               search_text=search_term)
        
        st.caption(f"Showing {len(filtered)} of {len(chunks)} chunks")
        
        # Display chunks
        for i, chunk in enumerate(filtered):
            with st.container():
                # Header for chunk
                c_header, c_meta = st.columns([3, 1])
                with c_header:
                    st.markdown(f"**Chunk {i+1} (C{i+1})** | ID: `{chunk.get('chunk_id', '')[:8]}...`")
                with c_meta:
                    st.caption(f"{chunk.get('token_count', 0)} tokens | {chunk.get('strategy', 'N/A')}")
                
                # Content
                col_orig, col_enriched = st.columns(2)
                
                with col_orig:
                    st.markdown("###### Original Text")
                    st.info(chunk.get('original_text', '(No original text)'))
                    
                with col_enriched:
                    st.markdown("###### Enriched Text (LLM Input)")
                    st.code(chunk.get('text', ''), language="text")
                
                st.divider()

    with tab_compare:
        st.write("Select chunks to compare side-by-side.")
        
        chunk_options = {f"C{i+1} - {c.get('chunk_id')[:8]}": c for i, c in enumerate(chunks)}
        selected_keys = st.multiselect("Choose chunks", options=list(chunk_options.keys()))
        
        if selected_keys:
            cols = st.columns(len(selected_keys))
            for idx, key in enumerate(selected_keys):
                chunk = chunk_options[key]
                with cols[idx]:
                    st.markdown(f"### {key}")
                    st.caption(f"Strategy: {chunk.get('strategy')}")
                    st.caption(f"Tokens: {chunk.get('token_count')}")
                    
                    st.markdown("**Enriched Text:**")
                    st.text_area(f"Text {idx}", chunk.get('text', ''), height=200)
                    
                    st.markdown("**Metadata:**")
                    st.json({k:v for k,v in chunk.items() if k not in ['text', 'original_text']})

    with tab_stats:
        stats = doc
        st.metric("Total Chunks", stats['chunk_count'])
        st.metric("Total Tokens", stats['total_tokens'])
        st.write("Strategies used:", stats['strategies_used'])
        
        # Histogram of token counts
        token_counts = [c.get('token_count', 0) for c in chunks]
        st.bar_chart(token_counts)

def main():
    st.sidebar.title("RAG Viewer 2.0")
    
    # 1. Configuration
    st.sidebar.header("1. Data Source")
    
    # Check for available chunk files in data/chunks
    available_files = list_chunk_files(Path("data/chunks"))
    
    selected_file_path = None
    chunks = []
    
    # Selectbox for available files
    if available_files:
        file_options = {f.name: f for f in available_files}
        selected_filename = st.sidebar.selectbox(
            "Select Chunks File", 
            options=list(file_options.keys()),
            index=0
        )
        if selected_filename:
            selected_file_path = file_options[selected_filename]
    
    # Option to upload a file (overrides selection)
    uploaded_file = st.sidebar.file_uploader("Or upload chunks.jsonl", type=['json', 'jsonl'])
    
    # Raw files dir configuration
    default_raw_dir = "raw_files"
    if Path(default_raw_dir).exists():
        raw_dir_input = st.sidebar.text_input("Raw Files Directory", value=default_raw_dir)
    else:
        raw_dir_input = st.sidebar.text_input("Raw Files Directory", value="")
        
    raw_files_dir = Path(raw_dir_input)
    
    # Load Chunks Logic
    if uploaded_file:
        chunks = load_chunks(uploaded_file)
        st.sidebar.success(f"Loaded chunks from upload: {len(chunks)} chunks")
    elif selected_file_path:
        chunks = load_chunks(selected_file_path)
        st.sidebar.success(f"Loaded chunks from {selected_file_path.name}: {len(chunks)} chunks")
    else:
        st.info("Please select or upload a chunks file.")
        return
        
    if not chunks:
        st.warning("No chunks loaded or file is empty.")
        return
        
    # Group by document
    documents = group_chunks_by_document(chunks)
    
    # 2. Document List
    st.sidebar.header("2. Documents")
    
    if not documents:
        st.sidebar.warning("No documents found in chunks.")
        return

    # -- NEW: Document Filter --
    doc_filter = st.sidebar.text_input("🔍 Filter documents", placeholder="Search by title or URL...")
    
    # Filter documents
    filtered_documents = filter_documents(documents, doc_filter)
    
    if not filtered_documents:
        st.sidebar.info("No documents match your search.")
        return

    # Sort documents by title
    doc_list = sorted(filtered_documents.values(), key=lambda x: x.get('source_title', 'Unknown'))
    
    # Create readable labels using helper
    # We map label -> url
    doc_options = {}
    for d in doc_list:
        label = get_document_label(d)
        # Ensure unique labels if multiple docs have same title (rare but possible)
        if label in doc_options:
            label = f"{label} ({d['url'][:20]}...)"
        doc_options[label] = d['url']
    
    if not doc_options:
         st.sidebar.warning("No documents to display.")
         return

    selected_label = st.sidebar.radio(
        "Select Document", 
        options=list(doc_options.keys())
    )
    
    if selected_label:
        selected_url = doc_options[selected_label]
        selected_doc = documents[selected_url]
        
        # Layout
        render_document_viewer(selected_doc, raw_files_dir)
        render_chunk_explorer(selected_doc)

if __name__ == "__main__":
    main()
