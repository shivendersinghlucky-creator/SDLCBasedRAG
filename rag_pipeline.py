"""
End-to-End RAG Pipeline: MinerU → Chunks → Embeddings → Pinecone → Knowledge Graph
===================================================================================
Complete pipeline for processing PDF documents into a searchable RAG system with knowledge graph.

Pipeline Steps:
1. Chunk MinerU output using semantic chunking
2. Generate embeddings using Vertex AI (gemini-embedding-001)
3. Upload to Pinecone vector database
4. Build knowledge graph with Neo4j and entity extraction

Usage:
    python rag_pipeline.py                    # Full pipeline
    python rag_pipeline.py --skip-chunking    # Use existing chunks
    python rag_pipeline.py --no-upload        # Generate embeddings only
    python rag_pipeline.py --no-graph         # Skip knowledge graph
"""

import os
import json
import sys
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

# Import our modules
from mineru_chunker import MinerUChunker, ChunkConfig
from pinecodeDB.pinecone_manager import PineconeManager
from graph_manager import KnowledgeGraphManager

# Vertex AI imports
from vertexai.language_models import TextEmbeddingModel
import vertexai

# Configuration
SERVICE_ACCOUNT_PATH = r"e:\research\gen-lang-client-0586546486-fabfa51373ae.json"
PROJECT_ID = "gen-lang-client-0586546486"
LOCATION = "us-central1"


class RAGPipeline:
    """
    Complete RAG pipeline orchestrator.
    
    Manages the full flow from PDF parsing to vector database.
    """
    
    def __init__(self, upload_to_pinecone: bool = True, build_knowledge_graph: bool = True):
        """Initialize pipeline components."""
        self.upload_to_pinecone = upload_to_pinecone
        self.build_knowledge_graph = build_knowledge_graph
        self.pinecone_manager = None
        self.embedding_model = None
        self.graph_manager = None
        self.stats = {
            'chunks_created': 0,
            'embeddings_generated': 0,
            'vectors_uploaded': 0,
            'start_time': None,
            'end_time': None
        }
    
    def setup_vertex_ai(self):
        """Initialize Vertex AI with service account credentials."""
        print("\n🔧 Setting up Vertex AI...")
        
        try:
            os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = SERVICE_ACCOUNT_PATH
            vertexai.init(project=PROJECT_ID, location=LOCATION)
            
            # Initialize embedding model
            self.embedding_model = TextEmbeddingModel.from_pretrained("gemini-embedding-001")
            
            print("✅ Vertex AI initialized successfully")
            return True
            
        except Exception as e:
            print(f"❌ Failed to initialize Vertex AI: {str(e)}")
            return False
    
    def setup_pinecone(self):
        """Initialize Pinecone connection."""
        if not self.upload_to_pinecone:
            print("\n⏭️  Skipping Pinecone setup (upload disabled)")
            return True
        
        print("\n🔧 Setting up Pinecone...")
        
        try:
            self.pinecone_manager = PineconeManager()
            
            # Create index if needed
            if not self.pinecone_manager.create_index_if_not_exists():
                print("⚠️  Failed to create/access Pinecone index")
                return False
            
            # Check storage
            stats = self.pinecone_manager.get_storage_stats()
            if 'error' not in stats:
                print(f"📊 Current storage: {stats.get('estimated_storage_gb', 0):.2f}GB / {stats.get('storage_limit_gb', 5)}GB")
            
            print("✅ Pinecone initialized successfully")
            return True
            
        except Exception as e:
            print(f"❌ Failed to initialize Pinecone: {str(e)}")
            print(f"💡 Make sure PINECONE_API_KEY is set in environment")
            return False
    
    def setup_knowledge_graph(self):
        """Initialize Knowledge Graph manager."""
        if not self.build_knowledge_graph:
            print("\n⏭️  Skipping Knowledge Graph setup (disabled)")
            return True
        
        print("\n🔧 Setting up Knowledge Graph...")
        
        try:
            self.graph_manager = KnowledgeGraphManager()
            print("✅ Knowledge Graph manager initialized")
            return True
            
        except Exception as e:
            print(f"❌ Failed to initialize Knowledge Graph: {str(e)}")
            return False
    
    def step1_chunking(
        self, 
        input_dir: str = "mineru_output",
        output_file: str = "chunking/chunks.json",
        chunk_size: int = 2000,  # Increased to keep sections together
        overlap: float = 0.2
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Step 1: Process MinerU output into semantic chunks.
        
        Returns:
            List of chunks or None if failed
        """
        print("\n" + "=" * 70)
        print("📝 STEP 1: Chunking MinerU Output")
        print("=" * 70)
        
        try:
            # Create configuration
            config = ChunkConfig(
                max_chunk_size=chunk_size,
                overlap_ratio=overlap
            )
            
            # Initialize chunker
            chunker = MinerUChunker(config)
            
            # Process all documents
            chunks = chunker.process_all(input_dir)
            
            if not chunks:
                print("⚠️  No chunks created")
                return None
            
            # Save chunks
            chunker.save(chunks, output_file)
            
            self.stats['chunks_created'] = len(chunks)
            return chunks
            
        except Exception as e:
            print(f"❌ Chunking failed: {str(e)}")
            return None
    
    def load_existing_chunks(self, chunks_file: str) -> Optional[List[Dict[str, Any]]]:
        """Load chunks from existing file."""
        print(f"\n📂 Loading existing chunks from {chunks_file}...")
        
        try:
            with open(chunks_file, 'r', encoding='utf-8') as f:
                chunks = json.load(f)
            
            print(f"✅ Loaded {len(chunks)} chunks")
            self.stats['chunks_created'] = len(chunks)
            return chunks
            
        except FileNotFoundError:
            print(f"❌ File not found: {chunks_file}")
            return None
        except Exception as e:
            print(f"❌ Failed to load chunks: {str(e)}")
            return None
    
    def step2_generate_embeddings(
        self, 
        chunks: List[Dict[str, Any]],
        batch_size: int = 10
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Step 2: Generate embeddings for all chunks.
        
        Returns:
            List of embedding records or None if failed
        """
        print("\n" + "=" * 70)
        print("🧮 STEP 2: Generating Embeddings")
        print("=" * 70)
        
        try:
            # Extract texts
            texts = [chunk['text'] for chunk in chunks]
            all_embeddings = []
            
            print(f"📝 Processing {len(texts)} chunks in batches of {batch_size}...")
            
            # Generate embeddings in batches
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                batch_num = i // batch_size + 1
                total_batches = (len(texts) + batch_size - 1) // batch_size
                
                print(f"🔄 Batch {batch_num}/{total_batches} ({len(batch_texts)} texts)...", end=" ")
                
                try:
                    # Generate embeddings
                    embeddings_response = self.embedding_model.get_embeddings(batch_texts)
                    batch_embeddings = [emb.values for emb in embeddings_response]
                    all_embeddings.extend(batch_embeddings)
                    
                    print(f"✅ Done")
                    
                    # Rate limiting
                    time.sleep(0.1)
                    
                except Exception as e:
                    print(f"❌ Error: {str(e)}")
                    # Continue with next batch
                    continue
            
            # Create embedding records
            embedding_records = []
            for chunk, embedding in zip(chunks, all_embeddings):
                record = {
                    'id': chunk['metadata']['chunk_id'],
                    'text': chunk['text'],
                    'metadata': chunk['metadata'],
                    'embedding': embedding,
                    'embedding_model': 'gemini-embedding-001',
                    'vector_dimension': len(embedding)
                }
                embedding_records.append(record)
            
            self.stats['embeddings_generated'] = len(embedding_records)
            
            print(f"\n✅ Generated {len(embedding_records)} embeddings")
            print(f"   Dimension: {len(all_embeddings[0]) if all_embeddings else 0}")
            
            return embedding_records
            
        except Exception as e:
            print(f"❌ Embedding generation failed: {str(e)}")
            return None
    
    def save_embeddings(self, embeddings: List[Dict[str, Any]], output_file: str):
        """Save embeddings to JSON file as backup."""
        print(f"\n💾 Saving embeddings to {output_file}...")
        
        try:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(embeddings, f, indent=2)
            
            print(f"✅ Embeddings saved successfully")
            
        except Exception as e:
            print(f"⚠️  Failed to save embeddings: {str(e)}")
    
    def step3_upload_to_pinecone(
        self, 
        embeddings: List[Dict[str, Any]],
        batch_size: int = 100
    ) -> bool:
        """
        Step 3: Upload embeddings to Pinecone.
        
        Returns:
            True if successful, False otherwise
        """
        if not self.upload_to_pinecone:
            print("\n⏭️  Skipping Pinecone upload (disabled)")
            return True
        
        print("\n" + "=" * 70)
        print("☁️  STEP 3: Uploading to Pinecone")
        print("=" * 70)
        
        try:
            # Check storage before upload
            if not self.pinecone_manager.check_storage_before_upload(len(embeddings)):
                print("⚠️  Storage limit would be exceeded. Aborting upload.")
                return False
            
            # Prepare vectors for Pinecone
            vectors = []
            for record in embeddings:
                # Convert page_numbers to list of strings (Pinecone requirement)
                page_nums = record['metadata'].get('page_numbers', [])
                page_numbers_str = [str(int(p)) for p in page_nums] if page_nums else []
                
                vector = {
                    'id': record['id'],
                    'values': record['embedding'],
                    'metadata': {
                        'text': record['text'][:1000],  # Limit text length in metadata
                        'page_numbers': page_numbers_str,
                        'content_type': record['metadata'].get('content_type', 'text'),
                        'pdf_name': record['metadata'].get('pdf_name', ''),
                        'char_count': record['metadata'].get('char_count', 0)
                    }
                }
                vectors.append(vector)
            
            # Upload in batches
            print(f"📤 Uploading {len(vectors)} vectors in batches of {batch_size}...")
            
            success_count = 0
            for i in range(0, len(vectors), batch_size):
                batch = vectors[i:i + batch_size]
                batch_num = i // batch_size + 1
                total_batches = (len(vectors) + batch_size - 1) // batch_size
                
                print(f"🔄 Batch {batch_num}/{total_batches} ({len(batch)} vectors)...", end=" ")
                
                try:
                    self.pinecone_manager.index.upsert(
                        vectors=batch,
                        namespace='default'
                    )
                    success_count += len(batch)
                    print(f"✅ Done")
                    
                except Exception as e:
                    print(f"❌ Error: {str(e)}")
                    continue
            
            self.stats['vectors_uploaded'] = success_count
            
            print(f"\n✅ Uploaded {success_count}/{len(vectors)} vectors successfully")
            
            # Show final storage stats
            stats = self.pinecone_manager.get_storage_stats()
            if 'error' not in stats:
                print(f"\n📊 Final Storage: {stats.get('estimated_storage_gb', 0):.2f}GB / {stats.get('storage_limit_gb', 5)}GB")
            
            return True
            
        except Exception as e:
            print(f"❌ Upload failed: {str(e)}")
            return False
    
    def step4_build_knowledge_graph(self, chunks: List[Dict[str, Any]]) -> bool:
        """
        Step 4: Build knowledge graph from chunks.
        
        Returns:
            True if successful, False otherwise
        """
        if not self.build_knowledge_graph:
            print("\n⏭️  Skipping Knowledge Graph build (disabled)")
            return True
        
        print("\n" + "=" * 70)
        print("🕸️  STEP 4: Building Knowledge Graph")
        print("=" * 70)
        
        try:
            # Transform chunks to expected format for graph manager
            transformed_chunks = []
            for idx, chunk in enumerate(chunks):
                transformed_chunk = {
                    'text': chunk['text'],
                    'metadata': {
                        'pdf_name': chunk['metadata'].get('pdf_name', 'Unknown'),
                        'page_number': chunk['metadata'].get('page_numbers', [0])[0] if chunk['metadata'].get('page_numbers') else 0,
                        'chunk_index': chunk['metadata'].get('chunk_id', str(idx)),  # Use chunk_id or index as fallback
                        'content_type': chunk['metadata'].get('content_type', 'text')
                    }
                }
                transformed_chunks.append(transformed_chunk)
            
            print(f"📝 Processing {len(transformed_chunks)} chunks for knowledge graph...")
            
            # Clear existing graph and build new one
            self.graph_manager.clear_graph()
            self.graph_manager.create_schema_constraints()
            
            success = self.graph_manager.build_graph_from_chunks(transformed_chunks)
            
            if success:
                print("✅ Knowledge Graph built successfully")
                # Show graph summary
                self.graph_manager.get_graph_summary()
                return True
            else:
                print("❌ Knowledge Graph build failed")
                return False
            
        except Exception as e:
            print(f"❌ Knowledge Graph build failed: {str(e)}")
            return False
    
    def run_full_pipeline(
        self,
        skip_chunking: bool = False,
        chunks_file: str = "chunking/chunks.json",
        embeddings_file: str = "embeddings.json",
        **kwargs
    ) -> bool:
        """
        Run the complete RAG pipeline.
        
        Args:
            skip_chunking: Use existing chunks file instead of re-chunking
            chunks_file: Path to chunks JSON file
            embeddings_file: Path to save embeddings
            **kwargs: Additional arguments for chunking
        
        Returns:
            True if pipeline completed successfully
        """
        self.stats['start_time'] = datetime.now()
        
        print("\n" + "=" * 70)
        print("🚀 RAG PIPELINE: MinerU → Chunks → Embeddings → Pinecone")
        print("=" * 70)
        
        # Setup
        if not self.setup_vertex_ai():
            return False
        
        if not self.setup_pinecone():
            return False
            
        if not self.setup_knowledge_graph():
            return False
        
        # Step 1: Chunking
        if skip_chunking:
            chunks = self.load_existing_chunks(chunks_file)
        else:
            chunks = self.step1_chunking(output_file=chunks_file, **kwargs)
        
        if not chunks:
            print("\n❌ Pipeline failed: No chunks available")
            return False
        
        # Step 2: Generate embeddings
        embeddings = self.step2_generate_embeddings(chunks)
        
        if not embeddings:
            print("\n❌ Pipeline failed: Embedding generation failed")
            return False
        
        # Save embeddings as backup
        self.save_embeddings(embeddings, embeddings_file)
        
        # Step 3: Upload to Pinecone
        if not self.step3_upload_to_pinecone(embeddings):
            print("\n⚠️  Pipeline completed with warnings: Upload failed")
            print("💡 Embeddings are saved locally and can be uploaded later")
        
        # Step 4: Build Knowledge Graph
        if not self.step4_build_knowledge_graph(chunks):
            print("\n⚠️  Pipeline completed with warnings: Knowledge Graph build failed")
            print("💡 Vector search will still work, but graph features will be unavailable")
        
        self.stats['end_time'] = datetime.now()
        self.print_final_stats()
        
        return True
    
    def print_final_stats(self):
        """Print final pipeline statistics."""
        duration = (self.stats['end_time'] - self.stats['start_time']).total_seconds()
        
        print("\n" + "=" * 70)
        print("📊 PIPELINE STATISTICS")
        print("=" * 70)
        print(f"✅ Chunks created:        {self.stats['chunks_created']}")
        print(f"✅ Embeddings generated:  {self.stats['embeddings_generated']}")
        print(f"✅ Vectors uploaded:      {self.stats['vectors_uploaded']}")
        if self.graph_manager:
            print(f"✅ Graph nodes created:   {self.graph_manager.stats['nodes_created']}")
            print(f"✅ Graph relationships:   {self.graph_manager.stats['relationships_created']}")
            print(f"✅ Entities extracted:    {self.graph_manager.stats['entities_extracted']}")
        print(f"⏱️  Total time:            {duration:.1f}s")
        print("=" * 70)
        print("\n🎉 Pipeline complete! Your RAG system with Knowledge Graph is ready.")


def main():
    """Main execution with CLI support."""
    parser = argparse.ArgumentParser(
        description="Run complete RAG pipeline: MinerU → Chunks → Embeddings → Pinecone"
    )
    parser.add_argument(
        '--skip-chunking',
        action='store_true',
        help='Use existing chunks file instead of re-chunking'
    )
    parser.add_argument(
        '--no-upload',
        action='store_true',
        help='Skip Pinecone upload (generate embeddings only)'
    )
    parser.add_argument(
        '--no-graph',
        action='store_true',
        help='Skip Knowledge Graph build'
    )
    parser.add_argument(
        '--chunks-file',
        default='chunking/chunks.json',
        help='Path to chunks JSON file (default: chunking/chunks.json)'
    )
    parser.add_argument(
        '--embeddings-file',
        default='embeddings.json',
        help='Path to save embeddings (default: embeddings.json)'
    )
    parser.add_argument(
        '--chunk-size',
        type=int,
        default=2000,
        help='Maximum chunk size in characters (default: 2000)'
    )
    parser.add_argument(
        '--overlap',
        type=float,
        default=0.2,
        help='Overlap ratio for text chunks (default: 0.2)'
    )
    parser.add_argument(
        '--input-dir',
        default='mineru_output',
        help='Input directory with MinerU outputs (default: mineru_output)'
    )
    
    args = parser.parse_args()
    
    # Create pipeline
    pipeline = RAGPipeline(upload_to_pinecone=not args.no_upload, build_knowledge_graph=not args.no_graph)
    
    # Run pipeline
    success = pipeline.run_full_pipeline(
        skip_chunking=args.skip_chunking,
        chunks_file=args.chunks_file,
        embeddings_file=args.embeddings_file,
        input_dir=args.input_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap
    )
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
