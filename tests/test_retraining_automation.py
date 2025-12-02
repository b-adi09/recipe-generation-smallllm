"""
Unit tests for Retraining Automation Components
"""

import unittest
from unittest.mock import MagicMock, patch, AsyncMock
import sys
import os
import json
from pathlib import Path
import asyncio

# Add project root and dpo_training dir to path
sys.path.append(str(Path(__file__).parent.parent))
sys.path.append(str(Path(__file__).parent.parent / "data_pipeline" / "05_dpo_training"))

# Import modules to test
with patch.dict(os.environ, {"NEON_DB_URL": "postgres://mock:5432/db"}):
    from backend.neon_db import NeonDatabase
    # Import directly since we added the path
    from check_retrain_trigger import check_and_trigger, export_feedback_data

class TestNeonDatabase(unittest.IsolatedAsyncioTestCase):
    async def test_connect_success(self):
        with patch.dict(os.environ, {"NEON_DB_URL": "postgres://mock:5432/db"}):
            db = NeonDatabase()
            with patch("asyncpg.create_pool", new_callable=AsyncMock) as mock_create_pool:
                mock_pool = AsyncMock()
                mock_create_pool.return_value = mock_pool
                
                await db.connect()
                
                mock_create_pool.assert_called_once()
                self.assertIsNotNone(db.pool)

    async def test_get_feedback_stats(self):
        db = NeonDatabase()
        db.pool = MagicMock()
        
        # Mock connection and fetchval
        mock_conn = AsyncMock()
        # Configure the context manager returned by acquire()
        mock_ctx = AsyncMock()
        mock_ctx.__aenter__.return_value = mock_conn
        mock_ctx.__aexit__.return_value = None
        
        db.pool.acquire.return_value = mock_ctx
        
        # Mock return values for total, likes, dislikes
        mock_conn.fetchval.side_effect = [100, 80, 20]
        
        stats = await db.get_feedback_stats()
        
        self.assertEqual(stats['total'], 100)
        self.assertEqual(stats['likes'], 80)
        self.assertEqual(stats['dislikes'], 20)
        self.assertEqual(stats['like_ratio'], 0.8)

class TestRetrainTrigger(unittest.IsolatedAsyncioTestCase):
    @patch("check_retrain_trigger.NeonDatabase")
    @patch("check_retrain_trigger.os.system")
    async def test_trigger_condition_met(self, mock_system, MockDB):
        # Setup Mock DB
        mock_db_instance = MockDB.return_value
        mock_db_instance.connect = AsyncMock()
        mock_db_instance.disconnect = AsyncMock()
        mock_db_instance.get_feedback_stats = AsyncMock(return_value={
            "total": 100,
            "likes": 85,
            "dislikes": 15,
            "like_ratio": 0.85
        })
        
        # Mock export function to avoid file I/O
        with patch("check_retrain_trigger.export_feedback_data", new_callable=AsyncMock) as mock_export:
            await check_and_trigger()
            
            # Verify export called
            mock_export.assert_called_once()
            
            # Verify system command (retraining script) called
            mock_system.assert_called_once()
            cmd = mock_system.call_args[0][0]
            self.assertIn("retrain_italian_gf.sh", cmd)
            self.assertIn("FEEDBACK_FILE=", cmd)

    @patch("check_retrain_trigger.NeonDatabase")
    @patch("check_retrain_trigger.os.system")
    async def test_trigger_condition_not_met(self, mock_system, MockDB):
        # Setup Mock DB with low stats
        mock_db_instance = MockDB.return_value
        mock_db_instance.connect = AsyncMock()
        mock_db_instance.disconnect = AsyncMock()
        mock_db_instance.get_feedback_stats = AsyncMock(return_value={
            "total": 50,
            "likes": 40,
            "dislikes": 10,
            "like_ratio": 0.80
        })
        
        await check_and_trigger()
        
        # Verify system command NOT called
        mock_system.assert_not_called()

if __name__ == '__main__':
    unittest.main()
