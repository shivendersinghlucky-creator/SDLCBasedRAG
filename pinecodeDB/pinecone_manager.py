#!/usr/bin/env python3
"""
Pinecone Vector Database Integration for RAG System

This module provides utilities for managing vector embeddings in Pinecone,
including index creation, data upload, search, and storage management.

Features:
- Automatic index creation and configuration
- Batch upload of embeddings with metadata
- Vector search with filtering
- Storage monitoring and cleanup (5GB demo limit)
- Error handling and validation
"""

import os
import json
import time
from typing import List, Dict, Any, Optional, Tuple
from pinecone import Pinecone, ServerlessSpec
import numpy as np

# Configuration
PINECONE_API_KEY = "pcsk_JsRt1_TFAfpW8ji2g61kzZp1h1RS9FsYV2A5TqEFpRavimmdoqL71T5ZX1nD19PSTLDRw"
PINECONE_ENVIRONMENT =  'us-east-1'
INDEX_NAME = 'sbi-recruitment-rag'
NAMESPACE = 'sbi_chunks'
VECTOR_DIMENSION = 3072  # gemini-embedding-001 dimension
METRIC = 'cosine'
STORAGE_LIMIT_GB = 5  # Demo limit

class PineconeManager:
    """Manages Pinecone vector database operations."""

    def __init__(self):
        """Initialize Pinecone client and validate configuration."""
        if not PINECONE_API_KEY:
            raise ValueError("PINECONE_API_KEY environment variable not set")

        print("🔧 Initializing Pinecone client...")
        self.pc = Pinecone(api_key=PINECONE_API_KEY)
        self.index = None
        print("✅ Pinecone client initialized")
        
        # Attempt to connect to existing index
        self._connect_to_index()
    
    def _connect_to_index(self):
        """Connect to existing index if it exists."""
        try:
            if INDEX_NAME in self.pc.list_indexes().names():
                self.index = self.pc.Index(INDEX_NAME)
                print(f"✅ Connected to index '{INDEX_NAME}'")
        except Exception as e:
            print(f"⚠️  Could not connect to index: {str(e)}")

    def create_index_if_not_exists(self) -> bool:
        """Create index if it doesn't exist."""
        try:
            # Check if index exists
            if INDEX_NAME not in self.pc.list_indexes().names():
                print(f"📝 Creating index '{INDEX_NAME}'...")

                self.pc.create_index(
                    name=INDEX_NAME,
                    dimension=VECTOR_DIMENSION,
                    metric=METRIC,
                    spec=ServerlessSpec(
                        cloud='aws',
                        region=PINECONE_ENVIRONMENT
                    )
                )

                # Wait for index to be ready
                print("⏳ Waiting for index to be ready...")
                while not self.pc.describe_index(INDEX_NAME).status['ready']:
                    time.sleep(1)

                print("✅ Index created successfully")
            else:
                print(f"✅ Index '{INDEX_NAME}' already exists")

            # Connect to index
            self.index = self.pc.Index(INDEX_NAME)
            return True

        except Exception as e:
            print(f"❌ Failed to create/access index: {str(e)}")
            return False

    def get_storage_stats(self) -> Dict[str, Any]:
        """Get current storage statistics."""
        try:
            stats = self.index.describe_index_stats()
            total_vectors = stats.total_vector_count
            namespaces = stats.namespaces

            # Estimate storage (rough calculation: 768 dims * 4 bytes/float + metadata)
            estimated_bytes = total_vectors * (VECTOR_DIMENSION * 4 + 1000)  # Rough estimate
            estimated_gb = estimated_bytes / (1024**3)

            return {
                'total_vectors': total_vectors,
                'namespaces': namespaces,
                'estimated_storage_gb': round(estimated_gb, 3),
                'storage_limit_gb': STORAGE_LIMIT_GB,
                'within_limit': estimated_gb < STORAGE_LIMIT_GB
            }
        except Exception as e:
            print(f"❌ Failed to get storage stats: {str(e)}")
            return {'error': str(e)}

    def check_storage_before_upload(self, new_vector_count: int) -> bool:
        """Check if upload would exceed storage limit."""
        try:
            stats = self.get_storage_stats()
            current_gb = stats.get('estimated_storage_gb', 0)
            
            # Estimate additional storage needed
            additional_gb = (new_vector_count * (VECTOR_DIMENSION * 4 + 1000)) / (1024**3)
            total_estimated = current_gb + additional_gb
            
            if total_estimated > STORAGE_LIMIT_GB:
                print(f"⚠️  Upload would exceed storage limit ({total_estimated:.2f}GB > {STORAGE_LIMIT_GB}GB)")
                return False
            
            return True
            
        except Exception as e:
            print(f"⚠️  Could not check storage: {str(e)}")
            return True  # Allow upload if check fails

    def clear_database_if_over_limit(self) -> bool:
        """Clear entire database if storage exceeds demo limit."""
        try:
            stats = self.get_storage_stats()

            if not stats.get('within_limit', True):
                print(f"⚠️  Storage limit exceeded ({stats['estimated_storage_gb']}GB > {STORAGE_LIMIT_GB}GB)")
                print("🗑️  Clearing database for demo purposes...")

                # Delete all vectors
                self.index.delete(delete_all=True, namespace=NAMESPACE)
                print("✅ Database cleared")

                # Verify cleanup
                time.sleep(2)  # Wait for deletion to complete
                new_stats = self.get_storage_stats()
                print(f"📊 New storage: {new_stats.get('estimated_storage_gb', 0)}GB")

                return True
            else:
                print(f"✅ Storage within limit ({stats.get('estimated_storage_gb', 0)}GB < {STORAGE_LIMIT_GB}GB)")
                return False

        except Exception as e:
            print(f"❌ Failed to check/clear storage: {str(e)}")
            return False

    def validate_database(self) -> Dict[str, Any]:
        """Validate database health and configuration."""
        validation_results = {
            'index_exists': False,
            'index_ready': False,
            'dimension_correct': False,
            'metric_correct': False,
            'namespace_exists': False,
            'vector_count': 0,
            'storage_stats': {},
            'overall_health': 'unknown'
        }

        try:
            # Check index existence
            indexes = self.pc.list_indexes().names()
            validation_results['index_exists'] = INDEX_NAME in indexes

            if validation_results['index_exists']:
                # Check index status
                index_info = self.pc.describe_index(INDEX_NAME)
                validation_results['index_ready'] = index_info.status.get('ready', False)

                # Check configuration
                validation_results['dimension_correct'] = index_info.dimension == VECTOR_DIMENSION
                validation_results['metric_correct'] = index_info.metric == METRIC

                # Connect and check namespace
                if not self.index:
                    self.index = self.pc.Index(INDEX_NAME)

                stats = self.get_storage_stats()
                validation_results['storage_stats'] = stats
                validation_results['vector_count'] = stats.get('total_vectors', 0)
                validation_results['namespace_exists'] = NAMESPACE in stats.get('namespaces', {})

            # Overall health assessment
            if (validation_results['index_exists'] and
                validation_results['index_ready'] and
                validation_results['dimension_correct'] and
                validation_results['metric_correct']):
                validation_results['overall_health'] = 'healthy'
            elif validation_results['index_exists']:
                validation_results['overall_health'] = 'needs_repair'
            else:
                validation_results['overall_health'] = 'not_initialized'

        except Exception as e:
            validation_results['error'] = str(e)
            validation_results['overall_health'] = 'error'

        return validation_results

    def upload_embeddings_batch(self, embeddings_data: List[Dict[str, Any]], batch_size: int = 10) -> bool:
        """Upload embeddings to Pinecone in batches."""
        try:
            if not self.index:
                raise ValueError("Index not connected")

            total_uploaded = 0

            for i in range(0, len(embeddings_data), batch_size):
                batch = embeddings_data[i:i + batch_size]
                print(f"📤 Uploading batch {i//batch_size + 1}/{(len(embeddings_data) + batch_size - 1)//batch_size} ({len(batch)} vectors)...")

                # Prepare vectors for upload
                vectors = []
                for item in batch:
                    # Create unique ID if not present
                    vector_id = item.get('id', f"chunk_{i + len(vectors)}")

                    # Prepare metadata
                    metadata = {
                        'text': item.get('text', '')[:1000],  # Limit text length
                        'chunk_id': item.get('metadata', {}).get('chunk_id', ''),
                        'page_numbers': [str(p) for p in item.get('metadata', {}).get('page_numbers', [])],  # Convert to strings
                        'content_types': item.get('metadata', {}).get('content_types', []),
                        'char_count': item.get('metadata', {}).get('char_count', 0),
                        'source': item.get('metadata', {}).get('source', ''),
                        'pdf_name': item.get('metadata', {}).get('pdf_name', '')
                    }

                    vectors.append({
                        'id': vector_id,
                        'values': item['embedding'],
                        'metadata': metadata
                    })

                # Upload batch
                self.index.upsert(vectors=vectors, namespace=NAMESPACE)
                total_uploaded += len(vectors)

                print(f"   ✅ Uploaded {len(vectors)} vectors")

                # Check storage after each batch
                if total_uploaded % 500 == 0:  # Check every 500 vectors
                    self.clear_database_if_over_limit()

            print(f"🎉 Successfully uploaded {total_uploaded} embeddings")
            return True

        except Exception as e:
            print(f"❌ Failed to upload embeddings: {str(e)}")
            return False

    def search_similar(self, query_embedding: List[float], top_k: int = 5, filter_metadata: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """Search for similar vectors."""
        try:
            if not self.index:
                raise ValueError("Index not connected")

            # Prepare search query
            search_params = {
                'vector': query_embedding,
                'top_k': top_k,
                'namespace': NAMESPACE,
                'include_metadata': True,
                'include_values': False
            }

            if filter_metadata:
                search_params['filter'] = filter_metadata

            # Perform search
            results = self.index.query(**search_params)

            # Format results
            formatted_results = []
            for match in results['matches']:
                formatted_results.append({
                    'id': match['id'],
                    'score': match['score'],
                    'metadata': match.get('metadata', {})
                })

            return formatted_results

        except Exception as e:
            print(f"❌ Search failed: {str(e)}")
            return []

    def delete_test_data(self) -> bool:
        """Delete only test/example data, keep production data."""
        try:
            # This is a placeholder - in practice, you'd identify test data by metadata
            # For now, we'll just clear a small test namespace if it exists
            test_namespace = f"{NAMESPACE}_test"

            # Check if test namespace exists and delete it
            stats = self.get_storage_stats()
            if test_namespace in stats.get('namespaces', {}):
                print(f"🧹 Deleting test namespace: {test_namespace}")
                self.index.delete(delete_all=True, namespace=test_namespace)
                print("✅ Test data cleared")
                return True
            else:
                print("ℹ️  No test data found to clear")
                return True

        except Exception as e:
            print(f"❌ Failed to clear test data: {str(e)}")
            return False

def main():
    """Main function for testing Pinecone operations."""
    print("=" * 60)
    print("🧪 PINECONE DATABASE VALIDATION & MANAGEMENT")
    print("=" * 60)

    try:
        # Initialize manager
        manager = PineconeManager()

        # Create index if needed
        if not manager.create_index_if_not_exists():
            return

        # Validate database
        print("\n🔍 Validating database...")
        validation = manager.validate_database()

        print("📊 Validation Results:")
        for key, value in validation.items():
            if key != 'storage_stats':
                print(f"   {key}: {value}")

        print("\n💾 Storage Stats:")
        storage = validation.get('storage_stats', {})
        for key, value in storage.items():
            print(f"   {key}: {value}")

        # Clear test data
        print("\n🧹 Clearing test data...")
        manager.delete_test_data()

        # Check storage limits
        print("\n📏 Checking storage limits...")
        manager.clear_database_if_over_limit()

        print("\n✅ Database validation and management completed!")

    except Exception as e:
        print(f"\n❌ Error: {str(e)}")

if __name__ == "__main__":
    main()