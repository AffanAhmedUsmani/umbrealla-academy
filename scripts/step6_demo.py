#!/usr/bin/env python3
"""
Step 6 Demo Script
Quick demonstration of real-time streaming capabilities.
"""

import asyncio
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.streaming.streaming_integration import Step6StreamingSystem

async def main():
    """Run Step 6 demonstration."""
    
    print("Step 6: Real-time Data Pipeline Demo")
    print("=" * 50)
    
    # Create system
    system = Step6StreamingSystem()
    
    try:
        # Run demo
        results = await system.run_demo(duration=30)
        
        print("\nDemo completed successfully!")
        print(f"   Total messages: {results['total_messages']}")
        print(f"   Data points: {results['total_data_points']}")
        print(f"   Alerts: {results['total_alerts']}")
        
    except KeyboardInterrupt:
        print("\nDemo interrupted")
    except Exception as e:
        print(f"\nDemo error: {e}")

if __name__ == "__main__":
    asyncio.run(main())
