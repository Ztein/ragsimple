#!/usr/bin/env python3
"""
Embedder Example - Concrete Implementation

This module provides a concrete implementation of the embedding generation process.
It reads chunks from data/chunks/chunks.jsonl, generates embeddings using OpenAI's
small embedding model, and saves them to data/riksbank.se.csv in the format
expected by the simple vector database.

Requirements:
1. Use OpenAI text-embedding-3-small
2. Idempotent (skip already processed chunks)
3. 20 parallel calls
4. Nice status output
"""

import asyncio
import json
import os
import csv
import sys
from pathlib import Path
from typing import List, Dict, Any, Set
from dataclasses import dataclass
import time

import pandas as pd
import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm

# Load environment variables
load_dotenv()

# Constants
CHUNKS_FILE = Path("data/chunks/chunks.jsonl")
OUTPUT_FILE = Path("data/riksbank.se.csv")
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536
MAX_CONCURRENCY = 20
BATCH_SIZE = 1  # Process chunks one by one in parallel workers

@dataclass
class ProcessingStats:
    total: int = 0
    completed: int = 0
    skipped: int = 0
    failed: int = 0
    in_progress: int = 0

    def __str__(self):
        remaining = self.total - self.completed - self.skipped - self.failed
        return (f"Status: {self.completed} processed, {self.skipped} skipped, "
                f"{self.failed} failed, {self.in_progress} in progress. "
                f"Remaining: {remaining}")

class EmbedderExample:
    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("Error: OPENAI_API_KEY not found in .env")
            sys.exit(1)
            
        self.client = AsyncOpenAI(api_key=api_key)
        self.stats = ProcessingStats()
        self.processed_ids: Set[str] = set()
        self.lock = asyncio.Lock()
        
    def load_existing_embeddings(self):
        """Load processed chunk IDs from existing CSV to ensure idempotency."""
        if not OUTPUT_FILE.exists():
            return

        print(f"Checking existing file {OUTPUT_FILE} for idempotency...")
        try:
            # Just read the chunk_id column to save memory
            # Assuming chunk_id is a column. If not, we might need to infer or check format.
            # vector_db.py doesn't explicitly list columns but expects 'embedding_*'
            # We should probably ensure we write 'chunk_id' as a column.
            
            # We'll read with pandas to be robust, but only specific columns if possible
            # But CSV might not have headers or might vary. 
            # Let's try to read just the first few columns or checking header
            
            # Check header first
            with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
                header = f.readline()
                if 'chunk_id' not in header:
                    print("Warning: Existing CSV does not appear to have 'chunk_id' column.")
                    return

            df = pd.read_csv(OUTPUT_FILE, usecols=['chunk_id'])
            self.processed_ids = set(df['chunk_id'].astype(str))
            self.stats.skipped = len(self.processed_ids)
            print(f"Found {self.stats.skipped} already processed chunks.")
            
        except Exception as e:
            print(f"Warning: Could not read existing embeddings: {e}")

    async def get_embedding(self, text: str) -> List[float]:
        """Call OpenAI API to get embedding."""
        try:
            response = await self.client.embeddings.create(
                input=text,
                model=EMBEDDING_MODEL
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error getting embedding: {e}")
            raise

    async def process_chunk(self, chunk: Dict[str, Any], csv_writer, file_handle):
        """Process a single chunk: embed and write to CSV."""
        chunk_id = chunk.get("chunk_id")
        if not chunk_id:
            return

        async with self.lock:
            if chunk_id in self.processed_ids:
                return
            self.stats.in_progress += 1

        try:
            text = chunk.get("text", "")
            if not text:
                raise ValueError("Empty text")

            # Get embedding
            vector = await self.get_embedding(text)

            # Prepare row
            row = chunk.copy()
            # Flatten metadata if needed, or keep as is? 
            # vector_db.py loads metadata from CSV columns. 
            # We should flatten metadata into columns for CSV friendliness.
            metadata = row.pop("metadata", {})
            for k, v in metadata.items():
                row[k] = v
            
            # Add embedding columns
            for i, val in enumerate(vector):
                row[f"embedding_{i+1}"] = val
            
            row["embedding_magnitude"] = np.linalg.norm(vector)

            # Write to file immediately (thread-safe via lock?)
            # In asyncio, we are in a single thread event loop, but we have concurrent tasks.
            # File I/O is blocking, so ideally we offload or just do it quick.
            # For simplicity in this example, we write in the main loop or protect with lock.
            
            async with self.lock:
                # Ensure we define the fieldnames correctly. 
                # DictWriter needs to know all fields. 
                # This is tricky if fields vary. 
                # We'll assume fields are consistent or we initialized writer with all possible fields.
                
                # Re-check processed_ids to be safe
                if chunk_id not in self.processed_ids:
                    csv_writer.writerow(row)
                    file_handle.flush() # Ensure written to disk
                    self.processed_ids.add(chunk_id)
                    self.stats.completed += 1
                    
        except Exception as e:
            # print(f"Failed to process {chunk_id}: {e}")
            async with self.lock:
                self.stats.failed += 1
        finally:
            async with self.lock:
                self.stats.in_progress -= 1

    async def run(self):
        print("=" * 60)
        print("Embedder Example - OpenAI Small Embeddings")
        print("=" * 60)
        
        if not CHUNKS_FILE.exists():
            print(f"Error: Chunks file not found: {CHUNKS_FILE}")
            return

        # Read chunks
        print(f"Reading chunks from {CHUNKS_FILE}...")
        chunks = []
        with open(CHUNKS_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    chunks.append(json.loads(line))
        
        self.stats.total = len(chunks)
        print(f"Total chunks found: {self.stats.total}")

        # Load existing state
        self.load_existing_embeddings()
        
        # Identify chunks to process
        chunks_to_process = [c for c in chunks if c.get("chunk_id") not in self.processed_ids]
        
        if not chunks_to_process:
            print("All chunks already processed!")
            return

        print(f"Chunks to process: {len(chunks_to_process)}")
        
        # Prepare CSV file
        # We need to know all field names beforehand for DictWriter
        # Inspect first chunk to get metadata keys
        sample_chunk = chunks[0]
        fieldnames = ["chunk_id", "text"]
        # Add metadata keys
        for k in sample_chunk.get("metadata", {}).keys():
            fieldnames.append(k)
        # Add embedding columns
        fieldnames.extend([f"embedding_{i+1}" for i in range(EMBEDDING_DIM)])
        fieldnames.append("embedding_magnitude")

        # Check if we need to write header
        file_exists = OUTPUT_FILE.exists()
        mode = 'a' if file_exists else 'w'
        
        if file_exists:
            # Read existing header to ensure consistency
            with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
                header_line = f.readline().strip()
                if header_line:
                    fieldnames = header_line.split(',')
        else:
            # Construct fieldnames from sample chunk
            sample_chunk = chunks[0]
            fieldnames = ["chunk_id", "text"]
            # Add metadata keys
            for k in sample_chunk.get("metadata", {}).keys():
                fieldnames.append(k)
            # Add embedding columns
            fieldnames.extend([f"embedding_{i+1}" for i in range(EMBEDDING_DIM)])
            fieldnames.append("embedding_magnitude")
        
        print("Starting processing with 20 parallel workers...")
        
        async with asyncio.Semaphore(MAX_CONCURRENCY):
            # Open file
            with open(OUTPUT_FILE, mode, newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                if not file_exists:
                    writer.writeheader()

                # Create tasks
                tasks = []
                # We use a semaphore to limit concurrency
                sem = asyncio.Semaphore(MAX_CONCURRENCY)

                async def worker(chunk):
                    async with sem:
                        await self.process_chunk(chunk, writer, csvfile)

                # Create progress bar
                pbar = tqdm(total=len(chunks_to_process), desc="Embedding", unit="chunk")
                
                # Update progress bar loop
                async def update_pbar():
                    last_completed = 0
                    while self.stats.completed + self.stats.failed < len(chunks_to_process):
                        current = self.stats.completed + self.stats.failed
                        diff = current - last_completed
                        if diff > 0:
                            pbar.update(diff)
                            last_completed = current
                            # Update description with full stats
                            pbar.set_description(f"Embedding (In progress: {self.stats.in_progress}, Failed: {self.stats.failed})")
                        await asyncio.sleep(0.1)
                    pbar.update(self.stats.completed + self.stats.failed - last_completed)
                    pbar.close()

                # Launch workers
                worker_tasks = [asyncio.create_task(worker(chunk)) for chunk in chunks_to_process]
                monitor_task = asyncio.create_task(update_pbar())
                
                await asyncio.gather(*worker_tasks)
                await monitor_task

        print("\n" + "=" * 60)
        print("Processing Complete!")
        print(str(self.stats))
        print("=" * 60)

def main():
    embedder = EmbedderExample()
    asyncio.run(embedder.run())

if __name__ == "__main__":
    main()

