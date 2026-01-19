# RAG System for PDF Documents - Complete Guide

## 📋 Project Overview

Complete RAG (Retrieval-Augmented Generation) system for PDF document question answering using:
- **MinerU**: PDF parsing with layout preservation
- **Vertex AI**: Embeddings (text-embedding-004) and LLM (Gemini 1.5 Flash)
- **Pinecone**: Vector database for semantic search
- **Semantic Chunking**: Intelligent content segmentation

## 🏗️ Architecture

```
PDF Documents
    ↓
MinerU Parser (Already Done)
    ↓
mineru_output/*.json
    ↓
mineru_chunker.py → Semantic Chunks
    ↓
rag_pipeline.py → Embeddings → Pinecone
    ↓
rag_chatbot.py → Answer Questions
```

## 📁 Project Structure

```
E:\research\
├── mineru_output/                          # MinerU parsed PDFs (INPUT)
│   ├── 1_Advertisement_Wealth_MGMT_02/
│   │   └── auto/
│   │       └── *_content_list.json         # Structured content
│   ├── Dataofcompany/
│   └── TestData/
│
├── mineru_chunker.py                       # ✨ NEW: Chunk creator
├── rag_pipeline.py                         # ✨ NEW: End-to-end pipeline
├── rag_chatbot.py                          # ✨ NEW: Conversational bot
│
├── chunking/
│   └── chunks.json                         # Generated chunks
│
├── embeddings.json                         # Generated embeddings (backup)
│
├── pinecodeDB/                             # Pinecone integration
│   ├── pinecone_manager.py
│   ├── generate_embeddings_pinecone.py
│   └── requirements.txt
│
└── gen-lang-client-*.json                  # Google Cloud credentials
```

## 🚀 Quick Start Guide

### Step 1: Install Dependencies

```powershell
# Install all required packages
pip install -r requirements.txt
```

### Step 2: Set Environment Variables

```powershell
# Set Pinecone API key
$env:PINECONE_API_KEY = "your-pinecone-api-key-here"
$env:PINECONE_ENVIRONMENT = "us-east-1"

# Get your API key from: https://app.pinecone.io/
```

### Step 3: Run the Pipeline

```powershell
# Full pipeline: Chunk → Embed → Upload to Pinecone
python rag_pipeline.py
```

This will:
1. ✅ Find all MinerU outputs in `mineru_output/`
2. ✅ Create semantic chunks (saved to `chunking/chunks.json`)
3. ✅ Generate embeddings using Vertex AI
4. ✅ Upload to Pinecone vector database

### Step 4: Ask Questions!

```powershell
# Interactive chat mode
python rag_chatbot.py

# Or single question mode
python rag_chatbot.py --query "What are the eligibility requirements?"
```

## 📚 Detailed Component Guide

### 1. MinerU Chunker (`mineru_chunker.py`)

**Purpose**: Convert MinerU JSON output into semantic chunks optimized for RAG

**Features**:
- ✅ Multi-document processing
- ✅ Semantic boundary detection (headings, sections)
- ✅ Table preservation with HTML → text conversion
- ✅ Image caption extraction
- ✅ Page-aware context (`[Page X]` prefixes)
- ✅ Configurable chunk size and overlap

**Usage**:
```powershell
# Process all documents in mineru_output/
python mineru_chunker.py

# Custom output location
python mineru_chunker.py --output custom/chunks.json

# Custom chunk size and overlap
python mineru_chunker.py --chunk-size 800 --overlap 0.25
```

**Configuration**:
- `max_chunk_size`: 1000 characters (default)
- `overlap_ratio`: 0.2 (20% overlap)
- `add_page_context`: True (adds page numbers)

### 2. RAG Pipeline (`rag_pipeline.py`)

**Purpose**: Complete orchestration from chunks to vector database

**Pipeline Steps**:
1. **Chunking**: Process MinerU output
2. **Embedding**: Generate vectors using Vertex AI
3. **Upload**: Store in Pinecone with metadata

**Usage**:
```powershell
# Full pipeline
python rag_pipeline.py

# Skip chunking (use existing chunks)
python rag_pipeline.py --skip-chunking

# Generate embeddings only (no upload)
python rag_pipeline.py --no-upload

# Custom configuration
python rag_pipeline.py --chunk-size 800 --overlap 0.25
```

**Output**:
- `chunking/chunks.json`: Semantic chunks
- `embeddings.json`: Embeddings backup
- Pinecone database: Uploaded vectors

### 3. RAG Chatbot (`rag_chatbot.py`)

**Purpose**: Interactive Q&A about your PDF documents

**Features**:
- ✅ Natural language queries
- ✅ Semantic search in Pinecone
- ✅ Context-aware answer generation
- ✅ Source citations with page numbers
- ✅ Conversation history
- ✅ Interactive & single-query modes

**Usage**:
```powershell
# Interactive mode
python rag_chatbot.py

# Single query
python rag_chatbot.py --query "What is the selection process?"

# Show retrieved context
python rag_chatbot.py --query "What are the vacancies?" --show-context

# Retrieve more context chunks
python rag_chatbot.py --query "Eligibility criteria?" --top-k 10
```

**Interactive Commands**:
- Type your question to get answers
- `history` - View conversation history
- `stats` - Show database statistics
- `quit` or `exit` - Exit chatbot

## 🔧 Configuration Files

### Pinecone Setup

Required environment variables:
```powershell
$env:PINECONE_API_KEY = "pcsk_xxxxx"
$env:PINECONE_ENVIRONMENT = "us-east-1"
```

### Google Cloud Setup

Already configured with:
- Service Account: `gen-lang-client-0586546486-fabfa51373ae.json`
- Project ID: `gen-lang-client-0586546486`
- Location: `us-central1`

## 📊 Chunking Strategy

### Text Chunks
- **Max Size**: 1000 characters
- **Overlap**: 20% (200 chars)
- **Boundaries**: Semantic (headings, sections, keywords)
- **Context**: Page numbers included

### Tables
- **Strategy**: Keep whole
- **Processing**: HTML → structured text
- **Preservation**: Row/column structure maintained

### Images
- **Strategy**: Caption extraction
- **Content**: Image captions + footnotes
- **Prefix**: `[IMAGE]` tag

## 🎯 Example Workflow

### Scenario: Add New PDF to System

1. **Parse PDF with MinerU** (already done in your workflow)
   ```powershell
   # Output goes to mineru_output/YourPDF/auto/*_content_list.json
   ```

2. **Process through pipeline**
   ```powershell
   python rag_pipeline.py
   ```
   
3. **Ask questions**
   ```powershell
   python rag_chatbot.py
   ```

### Scenario: Update Existing Data

```powershell
# Re-chunk all documents
python mineru_chunker.py

# Re-upload to Pinecone
python rag_pipeline.py --skip-chunking
```

## 💡 Advanced Usage

### Custom Chunking Strategy

Edit `mineru_chunker.py`:
```python
config = ChunkConfig(
    max_chunk_size=800,      # Smaller chunks
    overlap_ratio=0.3,        # More overlap
    include_tables=True,      # Include tables
    include_images=False,     # Skip images
    add_page_context=True     # Add page numbers
)
```

### Filter by PDF in Chatbot

Modify `rag_chatbot.py` to add filters:
```python
filters = {
    "pdf_name": {"$eq": "1_Advertisement_Wealth_MGMT_02"}
}
chunks = self.search_relevant_chunks(query_embedding, filters=filters)
```

### Batch Questions

```python
from rag_chatbot import RAGChatbot

bot = RAGChatbot()
bot.setup()

questions = [
    "What are the eligibility requirements?",
    "How to apply?",
    "What is the selection process?"
]

for q in questions:
    result = bot.ask(q)
    print(f"Q: {q}")
    print(f"A: {result['answer']}\n")
```

## 🔍 Monitoring & Debugging

### Check Pinecone Storage

```python
from pinecodeDB.pinecone_manager import PineconeManager

manager = PineconeManager()
stats = manager.get_storage_stats()
print(f"Vectors: {stats['total_vectors']}")
print(f"Storage: {stats['estimated_storage_gb']}GB")
```

### Inspect Chunks

```python
import json

with open('chunking/chunks.json', 'r') as f:
    chunks = json.load(f)

# Count by type
from collections import Counter
types = Counter(c['metadata']['content_type'] for c in chunks)
print(types)  # {'text': 150, 'table': 10, 'image': 5}
```

### View Conversation History

In interactive mode, type `history` to see all Q&A pairs.

## ⚠️ Important Notes

### Storage Limits
- Pinecone demo limit: 5GB
- Auto-cleanup when exceeded
- Embeddings saved locally as backup

### Rate Limits
- Vertex AI: Built-in delays between batches
- Pinecone: Batch upload (100 vectors/batch)

### Error Handling
- Pipeline continues on individual failures
- Failed batches logged but don't stop process
- Embeddings saved even if Pinecone upload fails

## 🐛 Troubleshooting

### "Pinecone index not found"
```powershell
# Run pipeline first to create index
python rag_pipeline.py
```

### "GOOGLE_APPLICATION_CREDENTIALS not set"
- Check `SERVICE_ACCOUNT_PATH` in scripts
- Verify JSON file exists at specified path

### "No MinerU outputs found"
- Ensure PDFs are parsed with MinerU first
- Check `mineru_output/` directory structure
- Look for `*_content_list.json` files

### Poor answer quality
- Increase `--top-k` to retrieve more context
- Adjust chunk size (smaller chunks = more precise)
- Check if relevant content is in MinerU output

## 📈 Performance Optimization

### Faster Chunking
- Process specific documents only
- Increase chunk size to reduce total chunks

### Better Retrieval
- Tune `top_k` parameter (default: 5)
- Add metadata filters
- Adjust chunk overlap for context

### Cost Reduction
- Use `--no-upload` to test without Pinecone
- Cache embeddings locally
- Batch multiple questions

## 🎉 Next Steps

1. ✅ Run the pipeline on your existing MinerU outputs
2. ✅ Test the chatbot with sample questions
3. ✅ Fine-tune chunk size and retrieval parameters
4. ✅ Add more PDFs and re-run pipeline
5. ✅ Build a web UI (optional)

## 📞 Support

For issues or questions:
1. Check error messages in console
2. Review logs in `mineru_processing.log`
3. Inspect intermediate outputs (`chunks.json`, `embeddings.json`)
4. Verify environment variables are set

---

**Last Updated**: January 15, 2026  
**Status**: ✅ Production Ready
