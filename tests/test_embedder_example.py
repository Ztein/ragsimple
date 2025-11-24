import unittest
from unittest.mock import MagicMock, patch, mock_open, AsyncMock
import asyncio
import json
from pathlib import Path
import sys
import os

# Add project root to path to import embedder_example
sys.path.append(str(Path(__file__).parent.parent))

from embedder_example import EmbedderExample, ProcessingStats

class TestEmbedderExample(unittest.IsolatedAsyncioTestCase):
    
    def setUp(self):
        # Mock environment variable
        self.env_patcher = patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"})
        self.env_patcher.start()

    def tearDown(self):
        self.env_patcher.stop()

    @patch("embedder_example.AsyncOpenAI")
    async def test_initialization(self, mock_openai):
        embedder = EmbedderExample()
        self.assertIsNotNone(embedder.client)
        self.assertIsInstance(embedder.stats, ProcessingStats)

    @patch("embedder_example.AsyncOpenAI")
    async def test_get_embedding(self, mock_openai):
        # Setup mock response
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=[0.1, 0.2, 0.3])]
        
        mock_client.embeddings.create = AsyncMock(return_value=mock_response)
        
        embedder = EmbedderExample()
        vector = await embedder.get_embedding("test text")
        
        self.assertEqual(vector, [0.1, 0.2, 0.3])
        mock_client.embeddings.create.assert_awaited_once()

    @patch("embedder_example.AsyncOpenAI")
    async def test_process_chunk_success(self, mock_openai):
        embedder = EmbedderExample()
        # Mock get_embedding directly to avoid full client mock setup
        embedder.get_embedding = AsyncMock(return_value=[0.1] * 1536)
        
        chunk = {
            "chunk_id": "test_chunk_1",
            "text": "Hello world",
            "metadata": {"source": "test"}
        }
        
        mock_writer = MagicMock()
        mock_file = MagicMock()
        
        await embedder.process_chunk(chunk, mock_writer, mock_file)
        
        self.assertEqual(embedder.stats.completed, 1)
        self.assertEqual(embedder.stats.failed, 0)
        self.assertIn("test_chunk_1", embedder.processed_ids)
        
        # Check if writer was called with correct data
        mock_writer.writerow.assert_called_once()
        call_args = mock_writer.writerow.call_args[0][0]
        self.assertEqual(call_args["chunk_id"], "test_chunk_1")
        self.assertEqual(call_args["embedding_1"], 0.1)
        self.assertEqual(call_args["source"], "test")

    @patch("embedder_example.AsyncOpenAI")
    async def test_process_chunk_idempotency(self, mock_openai):
        embedder = EmbedderExample()
        embedder.processed_ids.add("already_done")
        embedder.get_embedding = AsyncMock()
        
        chunk = {"chunk_id": "already_done", "text": "foo"}
        mock_writer = MagicMock()
        mock_file = MagicMock()
        
        await embedder.process_chunk(chunk, mock_writer, mock_file)
        
        embedder.get_embedding.assert_not_awaited()
        mock_writer.writerow.assert_not_called()

    @patch("embedder_example.AsyncOpenAI")
    async def test_process_chunk_failure(self, mock_openai):
        embedder = EmbedderExample()
        embedder.get_embedding = AsyncMock(side_effect=Exception("API Error"))
        
        chunk = {"chunk_id": "fail_chunk", "text": "foo"}
        mock_writer = MagicMock()
        mock_file = MagicMock()
        
        await embedder.process_chunk(chunk, mock_writer, mock_file)
        
        self.assertEqual(embedder.stats.failed, 1)
        self.assertEqual(embedder.stats.completed, 0)
        mock_writer.writerow.assert_not_called()

    @patch("embedder_example.pd.read_csv")
    @patch("builtins.open", new_callable=mock_open, read_data="chunk_id,text\n1,abc")
    def test_load_existing_embeddings(self, mock_file, mock_read_csv):
        embedder = EmbedderExample()
        
        # Mock pandas dataframe
        mock_df = MagicMock()
        mock_df.__getitem__.return_value.astype.return_value = ["1"]
        mock_read_csv.return_value = mock_df
        
        with patch("embedder_example.OUTPUT_FILE") as mock_path:
            mock_path.exists.return_value = True
            embedder.load_existing_embeddings()
            
            self.assertIn("1", embedder.processed_ids)
            self.assertEqual(embedder.stats.skipped, 1)

if __name__ == "__main__":
    unittest.main()

