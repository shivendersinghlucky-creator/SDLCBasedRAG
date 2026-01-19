#!/usr/bin/env python3
"""Clear old vectors and upload enhanced embeddings to Pinecone."""

import os
import json

# Set API key
os.environ['PINECONE_API_KEY'] = 'pcsk_5Ad2Kt_7T9fVQ5inDFceKgR7mASHXPAJ7BQSMZEWbkff2K2DUnazdm8VJNoR5Tpg3peSL2'

from pinecone_manager import PineconeManager

def main():
    print("=" * 60)
    print("CLEAR & UPLOAD ENHANCED EMBEDDINGS TO PINECONE")
    print("=" * 60)
    
    # Initialize
    pm = PineconeManager()
    
    # Check current stats
    stats = pm.get_storage_stats()
    print(f"\n📊 Current vectors: {stats.get('total_vectors', 0)}")
    
    # Clear old vectors
    print("\n🗑️  Clearing old vectors...")
    try:
        pm.index.delete(delete_all=True, namespace='sbi_chunks')
        print("✅ Old vectors cleared")
    except Exception as e:
        print(f"⚠️  Clear error (may be empty): {e}")
    
    # Load enhanced embeddings
    embeddings_file = r"e:\research\embeddings_enhanced.json"
    print(f"\n📂 Loading embeddings from {embeddings_file}...")
    with open(embeddings_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    embeddings = data['embeddings']
    print(f"✅ Loaded {len(embeddings)} embeddings")
    
    # Upload
    print("\n📤 Uploading to Pinecone...")
    success = pm.upload_embeddings_batch(embeddings)
    
    if success:
        # Verify
        import time
        time.sleep(2)  # Wait for indexing
        new_stats = pm.get_storage_stats()
        print(f"\n✅ Upload complete!")
        print(f"📊 New vector count: {new_stats.get('total_vectors', 0)}")
        print(f"💾 Storage used: {new_stats.get('estimated_storage_gb', 0):.4f} GB")
    else:
        print("\n❌ Upload failed")

if __name__ == "__main__":
    main()
