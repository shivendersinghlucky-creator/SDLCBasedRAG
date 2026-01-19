"""
MinerU Content Chunker for RAG Pipeline
========================================
Processes MinerU-parsed PDF content and creates semantic chunks optimized for RAG.

Features:
- Multi-document processing from mineru_output folder
- Intelligent semantic chunking (text, tables, images)
- Page-aware context preservation
- Configurable chunk sizes and overlap
- Metadata enrichment for better retrieval
- JSON output compatible with embedding pipeline

Usage:
    python mineru_chunker.py
    python mineru_chunker.py --output custom_chunks.json
    python mineru_chunker.py --chunk-size 800 --overlap 0.25
"""

import json
import re
import os
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import argparse


@dataclass
class ChunkConfig:
    """Configuration for chunking parameters"""
    max_chunk_size: int = 2000  # Maximum characters per chunk (increased to keep sections together)
    overlap_ratio: float = 0.2  # 20% overlap for context continuity
    include_tables: bool = True
    include_images: bool = True
    add_page_context: bool = True


class MinerUChunker:
    """
    Processes MinerU JSON output and creates semantic chunks for RAG.
    
    Chunking Strategy:
    - TEXT: Semantic boundaries (headings, sections) + size limits
    - TABLES: Keep whole, convert HTML to structured text
    - IMAGES: Extract captions with context
    - Page awareness: Add [Page X] prefixes for context
    """
    
    def __init__(self, config: Optional[ChunkConfig] = None):
        """Initialize chunker with configuration."""
        self.config = config or ChunkConfig()
        self.chunks = []
        
    def load_mineru_output(self, content_list_path: str) -> List[Dict[str, Any]]:
        """Load content_list.json from MinerU output."""
        print(f"📂 Loading MinerU output: {content_list_path}")
        
        with open(content_list_path, 'r', encoding='utf-8') as f:
            content_list = json.load(f)
        
        print(f"✅ Loaded {len(content_list)} content items")
        return content_list
    
    def find_all_mineru_outputs(self, base_dir: str = "mineru_output") -> List[Dict[str, str]]:
        """
        Find all content_list.json files in mineru_output directory.
        
        Returns:
            List of dicts with 'path' and 'pdf_name' keys
        """
        base_path = Path(base_dir)
        output_files = []
        
        for content_file in base_path.rglob("*_content_list.json"):
            pdf_name = content_file.parent.parent.name  # Get folder name
            output_files.append({
                'path': str(content_file),
                'pdf_name': pdf_name
            })
        
        print(f"🔍 Found {len(output_files)} MinerU output files")
        for f in output_files:
            print(f"   📄 {f['pdf_name']}")
        
        return output_files
    
    def is_semantic_boundary(self, text: str) -> bool:
        """
        Detect semantic boundaries for intelligent chunking.
        
        Boundaries:
        - ALL CAPS headings (≤10 words)
        - Numbered sections (1., 2., A., B.)
        - Section keywords (IMPORTANT, ELIGIBILITY, etc.)
        """
        text = text.strip()
        
        # ALL CAPS headings
        if text.isupper() and len(text.split()) <= 10:
            return True
        
        # Numbered sections
        if re.match(r'^[\d]+\.', text) or re.match(r'^[A-Z]\.', text):
            return True
        
        # Section keywords
        keywords = [
            'important', 'eligibility', 'requirements', 'procedure', 
            'selection', 'application', 'note', 'instructions', 
            'qualification', 'experience', 'vacancy', 'position'
        ]
        if any(kw in text.lower() for kw in keywords):
            return True
        
        return False
    
    def extract_table_text(self, table_html: str) -> str:
        """
        Convert HTML table to structured plain text.
        
        Preserves table structure while removing HTML tags for better readability.
        """
        if not table_html:
            return ""
        
        # Replace table rows with line breaks
        text = table_html.replace('</tr>', '\n')
        text = text.replace('</td>', ' | ')
        text = text.replace('</th>', ' | ')
        
        # Remove all HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\|\s*\|', '|', text)  # Remove empty cells
        
        # Clean up lines
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        return '\n'.join(lines)
    
    def generate_chunk_id(self, text: str, metadata: Dict) -> str:
        """Generate unique, content-based chunk ID using hash."""
        content = f"{text}_{metadata.get('page_numbers', [])}_{metadata.get('pdf_name', '')}"
        return hashlib.md5(content.encode()).hexdigest()[:16]
    
    def create_chunk(
        self, 
        text: str, 
        chunk_type: str,
        page_numbers: List[int],
        pdf_name: str,
        additional_meta: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """Create a standardized chunk object with metadata."""
        metadata = {
            "page_numbers": sorted(list(set(page_numbers))),
            "content_type": chunk_type,
            "char_count": len(text),
            "source": "mineru_parsed",
            "pdf_name": pdf_name
        }
        
        if additional_meta:
            metadata.update(additional_meta)
        
        # Generate unique chunk ID
        chunk_id = self.generate_chunk_id(text, metadata)
        metadata["chunk_id"] = chunk_id
        
        return {
            "text": text.strip(),
            "metadata": metadata
        }
    
    def chunk_text_content(
        self, 
        content_items: List[Dict], 
        pdf_name: str
    ) -> List[Dict[str, Any]]:
        """
        Process text content items with semantic chunking.
        
        Strategy:
        1. Detect semantic boundaries (headings, sections)
        2. Split at boundaries while maintaining context
        3. Apply size limits with overlap
        4. Add page context prefixes
        5. Keep boundaries WITH their following content (not isolated)
        """
        chunks = []
        current_chunk = ""
        current_pages = []
        overlap_size = int(self.config.max_chunk_size * self.config.overlap_ratio)
        
        for item in content_items:
            text = item.get("text", "").strip()
            page = item.get("page_idx", 0)
            
            if not text:
                continue
            
            # Check for semantic boundary
            is_boundary = self.is_semantic_boundary(text)
            
            # Split BEFORE boundary if current chunk has substantial content
            # This keeps the boundary WITH its following content
            if is_boundary and len(current_chunk.strip()) > 200:
                # Save current chunk
                chunks.append(self.create_chunk(
                    current_chunk,
                    "text",
                    current_pages,
                    pdf_name
                ))
                current_chunk = ""
                current_pages = []
            
            # Add page context prefix
            if self.config.add_page_context and page not in current_pages:
                current_chunk += f"[Page {page}] "
            
            current_chunk += text + " "
            current_pages.append(page)
            
            # Size check: Split if exceeds max chunk size
            # BUT don't split immediately after a boundary (keep section together)
            if len(current_chunk) > self.config.max_chunk_size and not is_boundary:
                # Save chunk
                chunks.append(self.create_chunk(
                    current_chunk[:self.config.max_chunk_size],
                    "text",
                    current_pages,
                    pdf_name
                ))
                
                # Keep overlap for context continuity
                overlap_start = self.config.max_chunk_size - overlap_size
                current_chunk = current_chunk[overlap_start:]
                current_pages = current_pages[-2:] if len(current_pages) > 2 else current_pages
        
        # Add final chunk
        if current_chunk.strip():
            chunks.append(self.create_chunk(
                current_chunk,
                "text",
                current_pages,
                pdf_name
            ))
        
        return chunks
    
    def process_document(self, content_list: List[Dict], pdf_name: str) -> List[Dict[str, Any]]:
        """
        Process a single document's content_list and create all chunks.
        
        Handles:
        - Text items (semantic chunking)
        - Table items (whole table preservation)
        - Image items (caption extraction)
        """
        chunks = []
        text_items = []
        
        for item in content_list:
            item_type = item.get("type", "unknown")
            page = item.get("page_idx", 0)
            
            # TABLES: Keep whole, extract structured text
            if item_type == "table" and self.config.include_tables:
                table_html = item.get("table_body", "")
                table_text = self.extract_table_text(table_html)
                
                if table_text:
                    chunk = self.create_chunk(
                        f"[TABLE]\n{table_text}",
                        "table",
                        [page],
                        pdf_name
                    )
                    chunks.append(chunk)
                continue
            
            # IMAGES: Extract captions
            if item_type == "image" and self.config.include_images:
                captions = item.get("image_caption", [])
                footnotes = item.get("image_footnote", [])
                
                caption_text = " ".join(captions) if captions else ""
                footnote_text = " ".join(footnotes) if footnotes else ""
                
                full_text = f"{caption_text} {footnote_text}".strip()
                
                if full_text:
                    chunk = self.create_chunk(
                        f"[IMAGE] {full_text}",
                        "image",
                        [page],
                        pdf_name
                    )
                    chunks.append(chunk)
                continue
            
            # TEXT: Collect for semantic chunking
            if item_type == "text":
                text_items.append(item)
        
        # Process all text items with semantic chunking
        if text_items:
            text_chunks = self.chunk_text_content(text_items, pdf_name)
            chunks.extend(text_chunks)
        
        return chunks
    
    def process_all_documents(self, base_dir: str = "mineru_output") -> List[Dict[str, Any]]:
        """
        Process all MinerU outputs in the base directory.
        
        Returns:
            Combined list of all chunks from all documents
        """
        all_chunks = []
        output_files = self.find_all_mineru_outputs(base_dir)
        
        if not output_files:
            print(f"⚠️  No MinerU output files found in {base_dir}/")
            return []
        
        for output_file in output_files:
            print(f"\n📝 Processing: {output_file['pdf_name']}")
            
            try:
                content_list = self.load_mineru_output(output_file['path'])
                chunks = self.process_document(content_list, output_file['pdf_name'])
                
                print(f"   ✅ Created {len(chunks)} chunks")
                print(f"      - Text: {sum(1 for c in chunks if c['metadata']['content_type'] == 'text')}")
                print(f"      - Tables: {sum(1 for c in chunks if c['metadata']['content_type'] == 'table')}")
                print(f"      - Images: {sum(1 for c in chunks if c['metadata']['content_type'] == 'image')}")
                
                all_chunks.extend(chunks)
                
            except Exception as e:
                print(f"   ❌ Error processing {output_file['pdf_name']}: {str(e)}")
                continue
        
        return all_chunks
    
    def save_chunks(self, chunks: List[Dict[str, Any]], output_path: str):
        """Save chunks to JSON file."""
        print(f"\n💾 Saving {len(chunks)} chunks to {output_path}")
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Chunks saved successfully")
        
        # Print statistics
        total_chars = sum(c['metadata']['char_count'] for c in chunks)
        avg_chars = total_chars / len(chunks) if chunks else 0
        
        print(f"\n📊 Chunking Statistics:")
        print(f"   Total chunks: {len(chunks)}")
        print(f"   Total characters: {total_chars:,}")
        print(f"   Average chunk size: {avg_chars:.0f} chars")
        print(f"   Documents processed: {len(set(c['metadata']['pdf_name'] for c in chunks))}")


def main():
    """Main execution function with CLI support."""
    parser = argparse.ArgumentParser(
        description="Process MinerU output into semantic chunks for RAG"
    )
    parser.add_argument(
        '--output', '-o',
        default='chunking/chunks.json',
        help='Output path for chunks JSON file (default: chunking/chunks.json)'
    )
    parser.add_argument(
        '--chunk-size', '-s',
        type=int,
        default=1000,
        help='Maximum chunk size in characters (default: 1000)'
    )
    parser.add_argument(
        '--overlap', '-ol',
        type=float,
        default=0.2,
        help='Overlap ratio for text chunks (default: 0.2)'
    )
    parser.add_argument(
        '--input-dir', '-i',
        default='mineru_output',
        help='Input directory with MinerU outputs (default: mineru_output)'
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("🔧 MinerU Content Chunker for RAG Pipeline")
    print("=" * 70)
    
    # Create configuration
    config = ChunkConfig(
        max_chunk_size=args.chunk_size,
        overlap_ratio=args.overlap
    )
    
    # Initialize chunker
    chunker = MinerUChunker(config)
    
    # Process all documents
    chunks = chunker.process_all_documents(args.input_dir)
    
    if chunks:
        # Save chunks
        chunker.save_chunks(chunks, args.output)
    else:
        print("⚠️  No chunks created. Check your MinerU output directory.")
    
    print("\n✅ Chunking complete!")


if __name__ == "__main__":
    main()
