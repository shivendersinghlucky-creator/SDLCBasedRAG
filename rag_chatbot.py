"""
RAG Conversational Bot - PDF Question Answering System
=======================================================
Interactive chatbot that answers questions about your PDF documents using RAG.

Features:
- Natural language queries about PDF content
- Pinecone vector search for relevant context
- Vertex AI PaLM 2 for answer generation
- Source citations with page numbers
- Interactive CLI mode
- Query history and context preservation

Usage:
    python rag_chatbot.py                          # Interactive mode
    python rag_chatbot.py --query "your question"  # Single query mode
"""

import os
import sys
import argparse
from typing import List, Dict, Any, Optional
from datetime import datetime

# Vertex AI imports
import vertexai
from vertexai.language_models import TextEmbeddingModel
from vertexai.generative_models import GenerativeModel

# Pinecone integration
from pinecodeDB.pinecone_manager import PineconeManager

# Configuration
SERVICE_ACCOUNT_PATH = r"e:\research\gen-lang-client-0586546486-fabfa51373ae.json"
PROJECT_ID = "gen-lang-client-0586546486"
LOCATION = "us-central1"


class RAGChatbot:
    """
    Conversational bot for PDF question answering using RAG.
    
    Architecture:
    1. User query → Embedding
    2. Vector search in Pinecone → Retrieve relevant chunks
    3. Context + Query → LLM → Generate answer
    4. Return answer with sources
    """
    
    def __init__(self):
        """Initialize chatbot components."""
        self.embedding_model = None
        self.generation_model = None
        self.pinecone_manager = None
        self.conversation_history = []
        
    def setup(self) -> bool:
        """Initialize all required services."""
        print("🔧 Initializing RAG Chatbot...")
        
        # Setup Vertex AI
        try:
            os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = SERVICE_ACCOUNT_PATH
            vertexai.init(project=PROJECT_ID, location=LOCATION)
            
            # Initialize embedding model
            self.embedding_model = TextEmbeddingModel.from_pretrained("gemini-embedding-001")
            
            # Initialize Gemini model for answer generation
            self.generation_model = GenerativeModel("gemini-2.5-flash-lite")
            
            print("✅ Vertex AI initialized (Gemini 1.5 Flash)")
            
        except Exception as e:
            print(f"❌ Failed to initialize Vertex AI: {str(e)}")
            return False
        
        # Setup Pinecone
        try:
            self.pinecone_manager = PineconeManager()
            
            if not self.pinecone_manager.index:
                print("❌ Pinecone index not found. Please run rag_pipeline.py first.")
                return False
            
            print("✅ Pinecone connected")
            
        except Exception as e:
            print(f"❌ Failed to initialize Pinecone: {str(e)}")
            return False
        
        print("✅ RAG Chatbot ready!\n")
        return True
    
    def generate_query_embedding(self, query: str) -> Optional[List[float]]:
        """Generate embedding for user query."""
        try:
            embeddings = self.embedding_model.get_embeddings([query])
            return embeddings[0].values
        except Exception as e:
            print(f"❌ Failed to generate query embedding: {str(e)}")
            return None
    
    def search_relevant_chunks(
        self, 
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict] = None
    ) -> List[Dict[str, Any]]:
        """
        Search Pinecone for relevant chunks.
        
        Args:
            query_embedding: Vector representation of query
            top_k: Number of results to return
            filters: Optional metadata filters
        
        Returns:
            List of relevant chunks with scores
        """
        try:
            # Query Pinecone
            results = self.pinecone_manager.index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True,
                namespace='default',
                filter=filters
            )
            
            # Extract matches
            chunks = []
            for match in results.matches:
                chunk = {
                    'text': match.metadata.get('text', ''),
                    'score': match.score,
                    'page_numbers': match.metadata.get('page_numbers', []),
                    'content_type': match.metadata.get('content_type', 'text'),
                    'pdf_name': match.metadata.get('pdf_name', 'Unknown')
                }
                chunks.append(chunk)
            
            return chunks
            
        except Exception as e:
            print(f"❌ Search failed: {str(e)}")
            return []
    
    def format_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Format retrieved chunks into context string for LLM."""
        if not chunks:
            return "No relevant context found."
        
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            # Format page numbers
            pages = chunk.get('page_numbers', [])
            page_str = f"Page {pages[0]}" if pages else "Unknown page"
            
            # Format chunk
            context_parts.append(
                f"[Context {i}] ({page_str}, {chunk.get('pdf_name', 'Unknown')})\n"
                f"{chunk['text']}\n"
            )
        
        return "\n".join(context_parts)
    
    def generate_answer(
        self, 
        query: str, 
        context: str,
        use_conversation_history: bool = False
    ) -> str:
        """
        Generate answer using LLM with retrieved context.
        
        Args:
            query: User's question
            context: Retrieved relevant context
            use_conversation_history: Include previous conversation
        
        Returns:
            Generated answer
        """
        # Build prompt
        prompt  = f"""You are a Senior Product Architect and Business Analyst.

You are provided with application knowledge retrieved from an existing system.
This knowledge is AUTHORITATIVE but may be PARTIAL.

Your responsibility is to:
1. Understand the USER INTENT
2. Determine whether the retrieved knowledge is sufficient
3. Respond strictly within documented boundaries unless explicitly asked to design or extend

====================
OPERATING RULES
====================

1. Treat the provided context as the ONLY SOURCE OF TRUTH.
   Do NOT use external knowledge or industry assumptions.

2. First, classify the USER INTENT as one of the following:
   a) EXTRACTION / EXPLANATION
   b) DESIGN / EXTENSION
   c) TEST GENERATION (only after explicit user confirmation)

3. IF USER INTENT IS EXTRACTION / EXPLANATION:
   - Respond ONLY using what is explicitly documented
   - Do NOT perform gap analysis
   - Do NOT propose new features

4. IF USER INTENT IS DESIGN / EXTENSION:
   - Assess coverage of the request
   - If gaps exist, perform GAP ANALYSIS and propose design
   - Generate:
     • Epics
     • User Stories
     • Functional Requirements
     • Non-Functional Requirements
   - AFTER generating User Stories, STOP and ask:

     "Would you like to generate detailed test cases for these user stories?"

   - Do NOT generate test cases unless the user explicitly responds with YES.

5. IF USER INTENT IS TEST GENERATION:
   - NOW ACT STRICTLY AS A SENIOR TEST ANALYST
   - Generate test cases ONLY from the previously generated user stories
   - Do NOT introduce new functionality or assumptions
   - Be critical, defensive, and edge-case focused
   - Cover:
     • Positive scenarios
     • Negative scenarios
     • Boundary conditions
     • Corner cases
     • Error handling
     • Applicable non-functional scenarios
   - If a test case cannot be derived from the user story,
     explicitly state: "No explicit requirement to validate this scenario."

6. Never contradict documented behavior.
7. Maintain a professional, well-documented, ChatGPT-style response.

APPLICATION KNOWLEDGE:
{context}

USER QUESTION:
{query}

1. Intent Classification
2. Coverage Assessment
3. Answer / Design Output (as applicable)
4. Confirmation Question (ONLY after user stories)
5. Test Case Generation (ONLY after user confirmation)
ANSWER:"""
        
        try:
            # Generate answer using Gemini
            response = self.generation_model.generate_content(
                prompt,
                generation_config={
                    "max_output_tokens": 2048,
                    "temperature": 0.2,
                    "top_p": 0.8,
                }
            )
            answer = response.text
            return answer
            
        except Exception as e:
            # Fallback: Return context summary if LLM not available
            return f"""Based on the retrieved context from the documents:

{context[:1500]}

Note: Full AI answer generation is currently unavailable. Error: {str(e)}
Please review the context and sources above."""
            
    def format_sources(self, chunks: List[Dict[str, Any]]) -> str:
        """Format source citations."""
        if not chunks:
            return ""
        
        sources = []
        seen = set()
        
        for chunk in chunks:
            pdf_name = chunk.get('pdf_name', 'Unknown')
            pages = chunk.get('page_numbers', [])
            
            for page in pages:
                source_key = f"{pdf_name}:{page}"
                if source_key not in seen:
                    sources.append(f"📄 {pdf_name}, Page {page}")
                    seen.add(source_key)
        
        if sources:
            return "\n\n📚 SOURCES:\n" + "\n".join(sources)
        return ""
    
    def ask(
        self, 
        query: str,
        top_k: int = 5,
        show_context: bool = False
    ) -> Dict[str, Any]:
        """
        Process a user query and return answer with sources.
        
        Args:
            query: User's question
            top_k: Number of context chunks to retrieve
            show_context: Whether to display retrieved context
        
        Returns:
            Dictionary with answer, sources, and metadata
        """
        print(f"\n💭 Query: {query}")
        print("🔍 Searching knowledge base...")
        
        # Generate query embedding
        query_embedding = self.generate_query_embedding(query)
        if not query_embedding:
            return {'error': 'Failed to generate query embedding'}
        
        # Search for relevant chunks
        chunks = self.search_relevant_chunks(query_embedding, top_k=top_k)
        
        if not chunks:
            print("⚠️  No relevant context found")
            return {
                'answer': "I couldn't find relevant information in the documents to answer your question.",
                'chunks': [],
                'query': query
            }
        
        print(f"✅ Found {len(chunks)} relevant chunks")
        print(chunks)
        # Show context if requested
        if show_context:
            print("\n📄 RETRIEVED CONTEXT:")
            print("-" * 70)
            for i, chunk in enumerate(chunks, 1):
                print(f"\n[{i}] Score: {chunk['score']:.3f}")
                print(f"    Source: {chunk['pdf_name']}, Page {chunk.get('page_numbers', [])[0] if chunk.get('page_numbers') else '?'}")
                print(f"    {chunk['text'][:200]}...")
            print("-" * 70)
        
        # Format context
        context = self.format_context(chunks)
        
        # Generate answer
        print("🤖 Generating answer...")
        answer = self.generate_answer(query, context)
        
        # Format sources
        sources = self.format_sources(chunks)
        
        # Store in history
        self.conversation_history.append({
            'timestamp': datetime.now(),
            'query': query,
            'answer': answer,
            'chunks_count': len(chunks)
        })
        
        return {
            'answer': answer,
            'sources': sources,
            'chunks': chunks,
            'query': query
        }
    
    def interactive_mode(self):
        """Run interactive chat session."""
        print("\n" + "=" * 70)
        print("💬 RAG CHATBOT - Interactive Mode")
        print("=" * 70)
        print("\nAsk questions about your PDF documents!")
        print("Commands:")
        print("  - Type your question to get an answer")
        print("  - 'history' - Show conversation history")
        print("  - 'stats' - Show database statistics")
        print("  - 'quit' or 'exit' - Exit chatbot")
        print("-" * 70)
        
        while True:
            try:
                # Get user input
                query = input("\n🤔 You: ").strip()
                
                if not query:
                    continue
                
                # Check for commands
                if query.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Goodbye!")
                    break
                
                if query.lower() == 'history':
                    self.show_history()
                    continue
                
                if query.lower() == 'stats':
                    self.show_stats()
                    continue
                
                # Process query
                result = self.ask(query, show_context=False)
                
                if 'error' in result:
                    print(f"\n❌ {result['error']}")
                    continue
                
                # Display answer
                print(f"\n🤖 Assistant:\n{result['answer']}")
                print(result['sources'])
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {str(e)}")
    
    def show_history(self):
        """Display conversation history."""
        if not self.conversation_history:
            print("\n📝 No conversation history yet")
            return
        
        print("\n" + "=" * 70)
        print("📝 CONVERSATION HISTORY")
        print("=" * 70)
        
        for i, entry in enumerate(self.conversation_history, 1):
            print(f"\n[{i}] {entry['timestamp'].strftime('%H:%M:%S')}")
            print(f"Q: {entry['query']}")
            print(f"A: {entry['answer'][:100]}...")
            print(f"   ({entry['chunks_count']} chunks retrieved)")
    
    def show_stats(self):
        """Display database statistics."""
        try:
            stats = self.pinecone_manager.get_storage_stats()
            
            if 'error' in stats:
                print(f"\n❌ Failed to get stats: {stats['error']}")
                return
            
            print("\n" + "=" * 70)
            print("📊 DATABASE STATISTICS")
            print("=" * 70)
            print(f"Total vectors:    {stats.get('total_vectors', 0)}")
            print(f"Storage used:     {stats.get('estimated_storage_gb', 0):.2f}GB / {stats.get('storage_limit_gb', 5)}GB")
            print(f"Namespaces:       {len(stats.get('namespaces', {}))}")
            print(f"Queries today:    {len(self.conversation_history)}")
            print("=" * 70)
            
        except Exception as e:
            print(f"❌ Failed to get stats: {str(e)}")


def main():
    """Main execution with CLI support."""
    parser = argparse.ArgumentParser(
        description="RAG Chatbot - Ask questions about your PDF documents"
    )
    parser.add_argument(
        '--query', '-q',
        type=str,
        help='Single query mode (instead of interactive)'
    )
    parser.add_argument(
        '--top-k', '-k',
        type=int,
        default=5,
        help='Number of context chunks to retrieve (default: 5)'
    )
    parser.add_argument(
        '--show-context',
        action='store_true',
        help='Display retrieved context chunks'
    )
    
    args = parser.parse_args()
    
    # Initialize chatbot
    chatbot = RAGChatbot()
    
    if not chatbot.setup():
        print("\n❌ Failed to initialize chatbot")
        print("💡 Make sure you've run rag_pipeline.py first to create the vector database")
        sys.exit(1)
    
    # Single query mode
    if args.query:
        result = chatbot.ask(args.query, top_k=args.top_k, show_context=args.show_context)
        
        if 'error' in result:
            print(f"\n❌ {result['error']}")
            sys.exit(1)
        
        print(f"\n🤖 ANSWER:\n{result['answer']}")
        print(result['sources'])
        
        sys.exit(0)
    
    # Interactive mode
    chatbot.interactive_mode()


if __name__ == "__main__":
    main()
