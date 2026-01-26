"""
MinerU Content Chunker for RAG Pipeline
======================================

Processes MinerU-parsed PDF content (JSON + Markdown) and creates
semantic chunks optimized for RAG.

Supported Inputs:
- MinerU *_content_list.json
- MinerU generated .md files

Outputs:
- RAG-ready JSON chunks with metadata

Usage:
    python mineru_chunker.py
    python mineru_chunker.py --chunk-size 1200 --overlap 0.25
"""

import json
import re
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import argparse


# =============================
# Configuration
# =============================
@dataclass
class ChunkConfig:
    max_chunk_size: int = 2000
    overlap_ratio: float = 0.2
    include_tables: bool = True
    include_images: bool = True
    add_page_context: bool = True


# =============================
# Chunker
# =============================
class MinerUChunker:

    def __init__(self, config: Optional[ChunkConfig] = None):
        self.config = config or ChunkConfig()

    # -------------------------------------------------
    # File discovery
    # -------------------------------------------------
    def find_all_inputs(self, base_dir: str) -> List[Dict[str, str]]:
        base_path = Path(base_dir)
        inputs = []

        # MinerU JSON outputs
        for json_file in base_path.rglob("*_content_list.json"):
            inputs.append({
                "type": "json",
                "path": str(json_file),
                "pdf_name": json_file.parent.parent.name
            })

        # Markdown outputs
        for md_file in base_path.rglob("*.md"):
            inputs.append({
                "type": "md",
                "path": str(md_file),
                "pdf_name": md_file.parent.name
            })

        print(f"🔍 Found {len(inputs)} input files (JSON + MD)")
        return inputs

    # -------------------------------------------------
    # Loaders
    # -------------------------------------------------
    def load_mineru_json(self, path: str) -> List[Dict[str, Any]]:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_markdown(self, path: str) -> List[Dict[str, Any]]:
        """
        Convert Markdown into MinerU-like text items
        """
        with open(path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()

        items = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            items.append({
                "type": "text",
                "text": line,
                "page_idx": 0,
                "source": "markdown"
            })
        return items

    # -------------------------------------------------
    # Semantic helpers
    # -------------------------------------------------
    def is_semantic_boundary(self, text: str) -> bool:
        text = text.strip()

        # Markdown headings
        if text.startswith("#"):
            return True

        # ALL CAPS headings
        if text.isupper() and len(text.split()) <= 10:
            return True

        # Numbered sections
        if re.match(r"^[0-9]+\.", text) or re.match(r"^[A-Z]\.", text):
            return True

        keywords = [
            "important", "eligibility", "requirements", "procedure",
            "instructions", "qualification", "experience", "note"
        ]
        return any(k in text.lower() for k in keywords)

    def extract_table_text(self, html: str) -> str:
        if not html:
            return ""
        html = html.replace("</tr>", "\n").replace("</td>", " | ").replace("</th>", " | ")
        html = re.sub(r"<[^>]+>", "", html)
        html = re.sub(r"\s+", " ", html)
        return html.strip()

    def generate_chunk_id(self, text: str, meta: Dict[str, Any]) -> str:
        base = f"{text}_{meta.get('pdf_name')}_{meta.get('page_numbers')}"
        return hashlib.md5(base.encode()).hexdigest()[:16]

    # -------------------------------------------------
    # Chunk creation
    # -------------------------------------------------
    def create_chunk(
        self,
        text: str,
        chunk_type: str,
        pages: List[int],
        pdf_name: str,
        source: str
    ) -> Dict[str, Any]:

        metadata = {
            "chunk_id": self.generate_chunk_id(text, {
                "pdf_name": pdf_name,
                "page_numbers": pages
            }),
            "content_type": chunk_type,
            "page_numbers": sorted(set(pages)),
            "char_count": len(text),
            "pdf_name": pdf_name,
            "source": source
        }

        return {
            "text": text.strip(),
            "metadata": metadata
        }

    # -------------------------------------------------
    # Text chunking
    # -------------------------------------------------
    def chunk_text(self, items: List[Dict[str, Any]], pdf_name: str, source: str):
        chunks = []
        current = ""
        pages = []
        overlap = int(self.config.max_chunk_size * self.config.overlap_ratio)

        for item in items:
            text = item.get("text", "").strip()
            page = item.get("page_idx", 0)
            if not text:
                continue

            boundary = self.is_semantic_boundary(text)

            if boundary and len(current) > 200:
                chunks.append(self.create_chunk(current, "text", pages, pdf_name, source))
                current = ""
                pages = []

            if self.config.add_page_context and page not in pages:
                current += f"[Page {page}] "

            current += text + " "
            pages.append(page)

            if len(current) > self.config.max_chunk_size and not boundary:
                chunks.append(self.create_chunk(
                    current[:self.config.max_chunk_size],
                    "text",
                    pages,
                    pdf_name,
                    source
                ))
                current = current[-overlap:]
                pages = pages[-2:]

        if current.strip():
            chunks.append(self.create_chunk(current, "text", pages, pdf_name, source))

        return chunks

    # -------------------------------------------------
    # Document processor
    # -------------------------------------------------
    def process_document(self, content: List[Dict[str, Any]], pdf_name: str, source: str):
        chunks = []
        text_items = []

        for item in content:
            item_type = item.get("type", "text")
            page = item.get("page_idx", 0)

            if item_type == "table" and self.config.include_tables:
                table_text = self.extract_table_text(item.get("table_body", ""))
                if table_text:
                    chunks.append(self.create_chunk(
                        f"[TABLE]\n{table_text}",
                        "table",
                        [page],
                        pdf_name,
                        source
                    ))

            elif item_type == "image" and self.config.include_images:
                caption = " ".join(item.get("image_caption", []))
                if caption:
                    chunks.append(self.create_chunk(
                        f"[IMAGE] {caption}",
                        "image",
                        [page],
                        pdf_name,
                        source
                    ))

            else:
                text_items.append(item)

        if text_items:
            chunks.extend(self.chunk_text(text_items, pdf_name, source))

        return chunks

    # -------------------------------------------------
    # Main pipeline
    # -------------------------------------------------
    def process_all(self, base_dir: str):
        all_chunks = []
        inputs = self.find_all_inputs(base_dir)

        for inp in inputs:
            print(f"\n📝 Processing {inp['pdf_name']} ({inp['type']})")

            if inp["type"] == "json":
                content = self.load_mineru_json(inp["path"])
                source = "mineru_json"
            else:
                content = self.load_markdown(inp["path"])
                source = "markdown"

            chunks = self.process_document(content, inp["pdf_name"], source)
            print(f"   ✅ {len(chunks)} chunks created")
            all_chunks.extend(chunks)

        return all_chunks

    def save(self, chunks: List[Dict[str, Any]], output: str):
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)

        print(f"\n💾 Saved {len(chunks)} chunks → {output}")


# =============================
# CLI
# =============================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="mineru_output")
    parser.add_argument("--output", default="chunking/chunks.json")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--overlap", type=float, default=0.2)
    args = parser.parse_args()

    config = ChunkConfig(
        max_chunk_size=args.chunk_size,
        overlap_ratio=args.overlap
    )

    chunker = MinerUChunker(config)
    chunks = chunker.process_all(args.input_dir)

    if chunks:
        chunker.save(chunks, args.output)
    else:
        print("⚠️ No chunks created")

    print("\n✅ Chunking complete")


if __name__ == "__main__":
    main()
