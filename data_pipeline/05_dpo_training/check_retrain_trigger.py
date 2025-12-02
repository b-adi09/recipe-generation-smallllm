"""
Check Neon DB for retraining triggers and execute retraining if conditions are met.
Trigger: Total feedback >= 100 AND Like ratio >= 80%
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

import json

# Add backend to path to import NeonDatabase
sys.path.append(str(Path(__file__).parent.parent.parent / "backend"))
from neon_db import NeonDatabase

async def export_feedback_data(db: NeonDatabase, output_file: Path):
    """Export 'Like' feedback for training"""
    print(f"📥 Exporting positive feedback to {output_file}...")
    
    if not db.pool:
        await db.connect()
        
    async with db.pool.acquire() as conn:
        # Fetch all 'Like' (rating=2) feedback
        rows = await conn.fetch("SELECT prompt, response FROM feedback WHERE rating = 2")
        
    with open(output_file, 'w', encoding='utf-8') as f:
        for row in rows:
            data = {
                "prompt": row['prompt'],
                "chosen": row['response'],
                "source": "user_feedback"
            }
            f.write(json.dumps(data, ensure_ascii=False) + '\n')
            
    print(f"✅ Exported {len(rows)} samples.")
    return len(rows)

async def check_and_trigger(test_mode: bool = False):
    print("🔍 Checking retraining triggers...")
    
    if test_mode:
        print("🧪 TEST MODE: Simulating 100 feedback items (85 likes, 15 dislikes)")
        stats = {
            "total": 100,
            "likes": 85,
            "dislikes": 15,
            "like_ratio": 0.85
        }
    else:
        db = NeonDatabase()
        await db.connect()
        stats = await db.get_feedback_stats()
        await db.disconnect()
    
    print(f"📊 Current Stats: Total={stats['total']}, Likes={stats['likes']}, Dislikes={stats['dislikes']}, Ratio={stats['like_ratio']:.2f}")
    
    # Trigger conditions
    MIN_TOTAL = 100
    MIN_LIKE_RATIO = 0.80
    
    if stats['total'] >= MIN_TOTAL:
        if stats['like_ratio'] >= MIN_LIKE_RATIO:
            print("🚀 Trigger condition MET! Starting retraining...")
            
            # Export data
            data_dir = Path(__file__).parent.parent.parent / "data_pipeline" / "data" / "feedback_data"
            data_dir.mkdir(parents=True, exist_ok=True)
            export_file = data_dir / "positive_feedback.jsonl"
            
            if test_mode:
                print(f"🧪 TEST MODE: Creating dummy feedback file at {export_file}")
                with open(export_file, 'w') as f:
                    f.write(json.dumps({"prompt": "test", "chosen": "test", "source": "mock"}) + "\n")
            else:
                await export_feedback_data(db, export_file)
            
            # Execute retraining script
            retrain_script = Path(__file__).parent.parent.parent / "retrain_italian_gf.sh"
            if retrain_script.exists():
                # Pass the feedback file to the script
                cmd = f"FEEDBACK_FILE={export_file} bash {retrain_script}"
                if test_mode:
                    cmd += " --dry-run"
                
                print(f"▶️ Executing: {cmd}")
                os.system(cmd)
            else:
                print(f"❌ Retraining script not found at {retrain_script}")
        else:
            print(f"Running normally. Like ratio {stats['like_ratio']:.2f} < {MIN_LIKE_RATIO}")
    else:
        print(f"Collecting data. Total {stats['total']} < {MIN_TOTAL}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run in test mode with mock data")
    args = parser.parse_args()

    # Check if NEON_DB_URL is set (unless in test mode)
    if not args.test and not os.getenv("NEON_DB_URL"):
        print("❌ NEON_DB_URL environment variable not set.")
        sys.exit(1)
        
    asyncio.run(check_and_trigger(test_mode=args.test))
