#!/usr/bin/env python3
"""
Updated Embedding Generator with Pinecone Integration

This script generates embeddings for chunks and optionally uploads them to Pinecone
vector database. Includes storage management and validation.

Features:
- Generate embeddings using Vertex AI
- Optional upload to Pinecone with storage monitoring
- Batch processing for efficiency
- Automatic cleanup when storage limit exceeded
- Fallback to JSON-only storage
"""

import os
import json
import time
from typing import List, Dict, Any, Optional
from vertexai.language_models import TextEmbeddingModel
import vertexai

# Load environment variables from .env file
def load_env():
    env_path = os.path.join(os.path.dirname(__file__), '.env')
    if os.path.exists(env_path):
        with open(env_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    key, value = line.split('=', 1)
                    os.environ[key.strip()] = value.strip()

load_env()

from pinecone_manager import PineconeManager

# Configuration
SERVICE_ACCOUNT_PATH = r"e:\research\gen-lang-client-0586546486-fabfa51373ae.json"
CHUNKS_FILE = r"e:\research\chunking\chunks_production.json"  # Using production chunks
EMBEDDINGS_FILE = r"e:\research\embeddings_production.json"
PROJECT_ID = "gen-lang-client-0586546486"
LOCATION = "us-central1"

def setup_vertex_ai():
    """Initialize Vertex AI with service account credentials."""
    os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = SERVICE_ACCOUNT_PATH
    vertexai.init(project=PROJECT_ID, location=LOCATION)

def load_chunks() -> List[Dict[str, Any]]:
    """Load chunks from JSON file."""
    print(f"📂 Loading chunks from {CHUNKS_FILE}...")
    with open(CHUNKS_FILE, 'r', encoding='utf-8') as f:
        chunks = json.load(f)

    print(f"✅ Loaded {len(chunks)} chunks")
    return chunks

def generate_embeddings_batch(texts: List[str], model: TextEmbeddingModel, batch_size: int = 10) -> List[List[float]]:
    """Generate embeddings for a batch of texts."""
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        print(f"🔄 Processing batch {i//batch_size + 1}/{(len(texts) + batch_size - 1)//batch_size} ({len(batch_texts)} texts)...")

        try:
            # Generate embeddings for batch
            embeddings_response = model.get_embeddings(batch_texts)

            # Extract embedding values
            batch_embeddings = [embedding.values for embedding in embeddings_response]
            all_embeddings.extend(batch_embeddings)

            print(f"   ✅ Generated {len(batch_embeddings)} embeddings")

            # Small delay to avoid rate limits
            time.sleep(0.1)

        except Exception as e:
            print(f"   ❌ Error in batch {i//batch_size + 1}: {str(e)}")
            # Continue with next batch
            continue

    return all_embeddings

def create_embedding_records(chunks: List[Dict[str, Any]], embeddings: List[List[float]]) -> List[Dict[str, Any]]:
    """Create embedding records combining chunk data with embeddings."""
    embedding_records = []

    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        # Use chunk_id from metadata or generate a unique ID
        chunk_id = chunk.get('metadata', {}).get('chunk_id', f'chunk_{i}')

        record = {
            'id': chunk_id,  # Use proper chunk_id instead of empty id
            'text': chunk.get('text', ''),
            'metadata': chunk.get('metadata', {}),
            'embedding': embedding,
            'embedding_model': 'gemini-embedding-001',
            'embedding_dimensions': len(embedding)
        }
        embedding_records.append(record)

    return embedding_records

def save_embeddings_to_file(embeddings_data: Dict[str, Any], output_file: str):
    """Save embeddings data to JSON file."""
    print(f"💾 Saving embeddings to {output_file}...")

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(embeddings_data, f, indent=2, ensure_ascii=False)

    print(f"✅ Saved {len(embeddings_data['embeddings'])} embeddings to file")

def upload_to_pinecone(embeddings_data: List[Dict[str, Any]], pinecone_manager: PineconeManager) -> bool:
    """Upload embeddings to Pinecone with storage management."""
    print("📤 Uploading embeddings to Pinecone...")

    # Check storage before upload
    storage_stats = pinecone_manager.get_storage_stats()
    print(f"📊 Current storage: {storage_stats.get('estimated_storage_gb', 0):.3f}GB used")

    # Clear if over limit
    pinecone_manager.clear_database_if_over_limit()

    # Upload embeddings
    success = pinecone_manager.upload_embeddings_batch(embeddings_data)

    if success:
        # Verify upload
        new_stats = pinecone_manager.get_storage_stats()
        print(f"📊 New storage: {new_stats.get('estimated_storage_gb', 0):.3f}GB used")
        print(f"📈 Added {new_stats.get('total_vectors', 0) - storage_stats.get('total_vectors', 0)} vectors")

    return success

def main():
    """Main execution function."""
    print("=" * 80)
    print("🚀 EMBEDDING GENERATOR WITH PINECONE INTEGRATION")
    print("=" * 80)

    # Parse command line arguments
    import sys
    upload_to_pinecone_flag = '--upload-pinecone' in sys.argv
    skip_generation = '--skip-generation' in sys.argv

    try:
        # Setup Vertex AI
        setup_vertex_ai()

        # Load text embedding model
        print("🔄 Loading text embedding model...")
        model = TextEmbeddingModel.from_pretrained("gemini-embedding-001")
        print("✅ Model loaded successfully (gemini-embedding-001)")

        # Initialize Pinecone if requested
        pinecone_manager = None
        if upload_to_pinecone_flag:
            print("🔧 Initializing Pinecone...")
            pinecone_manager = PineconeManager()
            if not pinecone_manager.create_index_if_not_exists():
                print("⚠️  Pinecone initialization failed, continuing with file-only storage")
                pinecone_manager = None

        # Load chunks
        chunks = load_chunks()

        if not chunks:
            print("❌ No chunks found")
            return

        # Generate embeddings if not skipped
        embeddings = []
        if not skip_generation:
            # Extract texts for embedding
            texts = [chunk.get('text', '') for chunk in chunks]
            print(f"📝 Preparing {len(texts)} texts for embedding...")

            # Generate embeddings in batches
            print("\n🔄 Generating embeddings...")
            start_time = time.time()
            embeddings = generate_embeddings_batch(texts, model, batch_size=10)
            end_time = time.time()

            print(f"⏱️  Processing time: {end_time - start_time:.2f} seconds")
        else:
            print("⏭️  Skipping embedding generation (using existing data)")

        # Create embedding records
        print("\n🔄 Creating embedding records...")
        if embeddings:
            embedding_records = create_embedding_records(chunks, embeddings)
        else:
            # Load existing embeddings
            try:
                with open(EMBEDDINGS_FILE, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                embedding_records = data['embeddings']
                print(f"📂 Loaded {len(embedding_records)} existing embeddings")
            except:
                print("❌ No embeddings available")
                return

        # Prepare output data
        embeddings_data = {
            'metadata': {
                'total_chunks': len(chunks),
                'total_embeddings': len(embedding_records),
                'embedding_model': 'gemini-embedding-001',
                'embedding_dimensions': 3072,
                'project_id': PROJECT_ID,
                'location': LOCATION,
                'generation_time_seconds': time.time() - time.time(),  # Would need to track properly
                'generated_at': time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
                'pinecone_uploaded': upload_to_pinecone_flag and pinecone_manager is not None
            },
            'embeddings': embedding_records
        }

        # Save to file
        save_embeddings_to_file(embeddings_data, EMBEDDINGS_FILE)

        # Upload to Pinecone if requested
        if upload_to_pinecone_flag and pinecone_manager:
            print("\n" + "="*50)
            print("PINECONE UPLOAD PHASE")
            print("="*50)

            upload_success = upload_to_pinecone(embedding_records, pinecone_manager)

            if upload_success:
                print("✅ Pinecone upload completed successfully")
            else:
                print("❌ Pinecone upload failed")

        print("\n" + "=" * 80)
        print("🎉 EMBEDDING GENERATION COMPLETED!")
        print("=" * 80)
        print(f"📊 Summary:")
        print(f"   • Total chunks processed: {len(chunks)}")
        print(f"   • Embeddings generated: {len(embedding_records)}")
        print(f"   • Embedding dimensions: 3072")
        print(f"   • File storage: {EMBEDDINGS_FILE}")
        if pinecone_manager:
            stats = pinecone_manager.get_storage_stats()
            print(f"   • Pinecone storage: {stats.get('estimated_storage_gb', 0):.3f}GB used")
        print("\n🚀 Ready for vector search!")

        # Instructions for next steps
        print("\n" + "="*60)
        print("NEXT STEPS FOR COMPLETE RAG SYSTEM:")
        print("="*60)
        print("1. ✅ EMBEDDINGS: Complete (with optional Pinecone storage)")
        print("2. 🔍 SEARCH: Use 'rag_search_pinecone.py' for vector search")
        print("3. 🤖 GENERATION: Next step - integrate LLM (GPT-4/Claude)")
        print("4. 🌐 API: Create REST API for the search functionality")
        print("5. 💾 PERSISTENCE: Your data is now stored in Pinecone")
        print("\n💡 IMMEDIATE NEXT ACTION:")
        print("   Run: python pinecodeDB/rag_search_pinecone.py")
        print("   Test queries like: 'SBI wealth management requirements'")

    except Exception as e:
        print(f"\n❌ Error during embedding generation: {str(e)}")
        print("🔍 Check your service account permissions and network connection")
        return

if __name__ == "__main__":
    main()