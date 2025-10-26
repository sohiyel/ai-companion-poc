#!/usr/bin/env python3
"""
Backfill script to generate embeddings for existing facts.

This script processes all facts in the database that don't have embeddings yet
and generates them in batches to avoid API rate limits.
"""

import asyncio
import sys
from pathlib import Path

# Add backend to path
backend_path = Path(__file__).parent.parent
sys.path.insert(0, str(backend_path))

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import SystemConfig
from src.db.database import DatabaseManager
from src.db.models import UserFact
from src.services.embedding_service import EmbeddingService


async def generate_fact_embeddings(
    batch_size: int = 50,
    dry_run: bool = False,
):
    """
    Generate embeddings for all facts that don't have them.

    Args:
        batch_size: Number of facts to process in each batch
        dry_run: If True, don't actually update the database
    """
    # Initialize services
    config = SystemConfig.from_env()
    db_manager = DatabaseManager()
    embedding_service = EmbeddingService(
        model=config.embedding_model,
        enable_cache=config.enable_embedding_cache,
    )

    print("Starting fact embedding generation...")
    print(f"Batch size: {batch_size}")
    print(f"Dry run: {dry_run}")
    print()

    try:
        async with db_manager.get_session() as session:
            # Count total facts without embeddings
            count_stmt = select(UserFact).where(UserFact.embedding.is_(None))
            result = await session.execute(count_stmt)
            total_facts = len(result.scalars().all())

            print(f"Found {total_facts} facts without embeddings")

            if total_facts == 0:
                print("✓ All facts already have embeddings!")
                return

            if dry_run:
                print("\n✓ Dry run complete. No changes made.")
                return

            # Process facts in batches
            processed = 0
            errors = 0

            while processed < total_facts:
                # Fetch next batch
                stmt = (
                    select(UserFact)
                    .where(UserFact.embedding.is_(None))
                    .limit(batch_size)
                )
                result = await session.execute(stmt)
                facts = result.scalars().all()

                if not facts:
                    break

                print(f"\nProcessing batch {processed // batch_size + 1}...")

                # Generate embeddings for batch
                fact_texts = []
                for fact in facts:
                    # Create text representation of fact
                    fact_text = f"{fact.fact_key}: {fact.fact_value}"
                    if fact.fact_category:
                        fact_text += f" ({fact.fact_category})"
                    fact_texts.append(fact_text)

                try:
                    # Generate embeddings in batch
                    embedding_results = await embedding_service.generate_embeddings_batch(
                        fact_texts
                    )

                    # Update facts with embeddings
                    for fact, embedding_result in zip(facts, embedding_results):
                        fact.embedding = embedding_result.embedding

                    # Commit batch
                    await session.commit()

                    processed += len(facts)
                    print(f"  ✓ Processed {len(facts)} facts ({processed}/{total_facts})")

                except Exception as e:
                    print(f"  ✗ Error processing batch: {e}")
                    errors += len(facts)
                    await session.rollback()
                    # Continue with next batch

            print(f"\n{'='*60}")
            print(f"Embedding generation complete!")
            print(f"Total facts processed: {processed}")
            print(f"Errors: {errors}")
            print(f"{'='*60}")

            # Print embedding service stats
            stats = embedding_service.get_stats()
            print(f"\nEmbedding Service Stats:")
            print(f"  API calls: {stats['api_calls']}")
            print(f"  Cache hits: {stats['cache_hits']}")
            print(f"  Cache hit rate: {stats['cache_hit_rate']:.1%}")

    finally:
        await embedding_service.close()


async def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate embeddings for existing facts"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Number of facts to process in each batch (default: 50)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Count facts that need embeddings without making changes",
    )

    args = parser.parse_args()

    try:
        await generate_fact_embeddings(
            batch_size=args.batch_size,
            dry_run=args.dry_run,
        )
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
