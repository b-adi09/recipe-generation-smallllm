"""
Neon DB (PostgreSQL) handler for user feedback
"""

import os
import asyncpg
from typing import Dict, List, Optional
from datetime import datetime

class NeonDatabase:
    def __init__(self):
        self.connection_string = os.getenv("NEON_DB_URL")
        self.pool = None

    async def connect(self):
        """Create connection pool"""
        if not self.connection_string:
            print("⚠️ NEON_DB_URL not set. Feedback features will be disabled.")
            return

        try:
            self.pool = await asyncpg.create_pool(self.connection_string)
            
            # Initialize table if not exists
            async with self.pool.acquire() as conn:
                await conn.execute("""
                    CREATE TABLE IF NOT EXISTS feedback (
                        id SERIAL PRIMARY KEY,
                        prompt TEXT,
                        response TEXT,
                        rating INTEGER, -- 0: No feedback, 1: Dislike, 2: Like
                        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)
            print("✅ Connected to Neon DB")
        except Exception as e:
            print(f"❌ Failed to connect to Neon DB: {e}")

    async def disconnect(self):
        """Close connection pool"""
        if self.pool:
            await self.pool.close()

    async def add_feedback(self, prompt: str, response: str, rating: int):
        """Add user feedback"""
        if not self.pool:
            return

        async with self.pool.acquire() as conn:
            await conn.execute("""
                INSERT INTO feedback (prompt, response, rating)
                VALUES ($1, $2, $3)
            """, prompt, response, rating)

    async def get_feedback_stats(self) -> Dict:
        """Get feedback statistics"""
        if not self.pool:
            return {"total": 0, "likes": 0, "dislikes": 0}

        async with self.pool.acquire() as conn:
            total = await conn.fetchval("SELECT COUNT(*) FROM feedback WHERE rating > 0")
            likes = await conn.fetchval("SELECT COUNT(*) FROM feedback WHERE rating = 2")
            dislikes = await conn.fetchval("SELECT COUNT(*) FROM feedback WHERE rating = 1")

        return {
            "total": total,
            "likes": likes,
            "dislikes": dislikes,
            "like_ratio": likes / total if total > 0 else 0
        }
