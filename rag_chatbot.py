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
import json
import argparse
from typing import List, Dict, Any, Optional
from datetime import datetime

# Vertex AI imports
import vertexai
from vertexai.language_models import TextEmbeddingModel
from vertexai.generative_models import GenerativeModel

# Pinecone integration
from pinecodeDB.pinecone_manager import PineconeManager
from graph_manager import KnowledgeGraphManager

# Configuration
SERVICE_ACCOUNT_PATH = r"e:\research\gen-lang-client-0586546486-fabfa51373ae.json"
PROJECT_ID = "gen-lang-client-0586546486"
LOCATION = "us-central1"
SESSION_FILE = r"e:\research\session_state.json"
SESSION_EXPIRY_HOURS = 1  # Session expires after 1 hour of inactivity


class RAGChatbot:
    """
    Conversational bot for PDF question answering using RAG.
    
    Architecture:
    1. User query → Embedding
    2. Vector search in Pinecone → Retrieve relevant chunks
    3. Context + Query → LLM → Generate answer
    4. Return answer with sources
    """
    
    def __init__(self, load_previous_session: bool = False):
        """Initialize chatbot components."""
        self.embedding_model = None
        self.generation_model = None
        self.pinecone_manager = None
        self.graph_manager = None
        self.conversation_history = []
        self.load_previous_session = load_previous_session
        
        # Session memory for multi-turn conversations
        self.session_context = {
            "last_query": None,
            "last_response": None,
            "last_chunks": [],
            "pending_action": None,  # e.g., "AWAITING_TEST_CONFIRMATION"
            "conversation_turns": []  # Full conversation for LLM context
        }
        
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
        
        # Setup Knowledge Graph
        try:
            self.graph_manager = KnowledgeGraphManager()
            print("✅ Knowledge Graph connected")
            
        except Exception as e:
            print(f"⚠️  Knowledge Graph not available: {str(e)}")
            print("💡 Graph features will be disabled, but vector search will still work")
            self.graph_manager = None
        
        print("✅ RAG Chatbot ready!\n")
        
        # Load previous session if requested
        if self.load_previous_session:
            self.load_session()
        
        return True
    
    def save_session(self):
        """Save session context to file for persistence between runs."""
        try:
            # Prepare session data (exclude non-serializable items)
            session_data = {
                "last_query": self.session_context.get("last_query"),
                "last_response": self.session_context.get("last_response"),
                "pending_action": self.session_context.get("pending_action"),
                "conversation_turns": self.session_context.get("conversation_turns", []),
                "last_chunks": self.session_context.get("last_chunks", []),
                "saved_at": datetime.now().isoformat()
            }
            
            with open(SESSION_FILE, 'w', encoding='utf-8') as f:
                json.dump(session_data, f, indent=2, ensure_ascii=False)
            
            print(f"💾 Session saved to {SESSION_FILE}")
            
        except Exception as e:
            print(f"⚠️ Failed to save session: {str(e)}")
    
    def load_session(self):
        """Load session context from file."""
        try:
            if not os.path.exists(SESSION_FILE):
                print("ℹ️ No previous session found. Starting fresh.")
                return False
            
            with open(SESSION_FILE, 'r', encoding='utf-8') as f:
                session_data = json.load(f)
            
            # Check session expiry
            saved_at = session_data.get("saved_at")
            if saved_at:
                saved_time = datetime.fromisoformat(saved_at)
                hours_elapsed = (datetime.now() - saved_time).total_seconds() / 3600
                
                if hours_elapsed > SESSION_EXPIRY_HOURS:
                    print(f"⚠️ Previous session expired ({hours_elapsed:.1f} hours old). Starting fresh.")
                    os.remove(SESSION_FILE)
                    return False
            
            # Restore session context
            self.session_context["last_query"] = session_data.get("last_query")
            self.session_context["last_response"] = session_data.get("last_response")
            self.session_context["pending_action"] = session_data.get("pending_action")
            self.session_context["conversation_turns"] = session_data.get("conversation_turns", [])
            self.session_context["last_chunks"] = session_data.get("last_chunks", [])
            
            print(f"✅ Previous session loaded")
            if self.session_context.get("pending_action"):
                print(f"   📝 Pending action: {self.session_context['pending_action']}")
            if self.session_context.get("last_query"):
                query_preview = self.session_context['last_query'][:50] + "..." if len(self.session_context['last_query']) > 50 else self.session_context['last_query']
                print(f"   📋 Last query: {query_preview}")
            
            return True
            
        except Exception as e:
            print(f"⚠️ Failed to load session: {str(e)}")
            return False
    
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
    
    def get_graph_context(self, chunks: List[Dict[str, Any]]) -> str:
        """
        Get additional context from knowledge graph based on retrieved chunks.
        
        Args:
            chunks: Retrieved chunks from vector search
            
        Returns:
            Additional context string from graph relationships
        """
        if not self.graph_manager or not chunks:
            return ""
        
        try:
            # Extract entities mentioned in the chunks
            chunk_entities = set()
            for chunk in chunks:
                # Query entities mentioned in chunks that contain similar text
                text_snippet = chunk['text'][:200]  # Use first 200 chars as identifier
                
                with self.graph_manager.driver.session(database=self.graph_manager.neo4j_database) as session:
                    result = session.run("""
                        MATCH (c:Chunk)-[:MENTIONS]->(e:Entity)
                        WHERE c.text CONTAINS $text_snippet
                        RETURN e.name as entity_name, e.type as entity_type, e.description as description
                        LIMIT 10
                    """, text_snippet=text_snippet)
                    
                    for record in result:
                        chunk_entities.add((record['entity_name'], record['entity_type'], record['description']))
            
            if not chunk_entities:
                return ""
            
            # Get relationships between these entities
            entity_names = [name for name, _, _ in chunk_entities]
            graph_context_parts = []
            
            with self.graph_manager.driver.session(database=self.graph_manager.neo4j_database) as session:
                # Get relationships between entities
                result = session.run("""
                    MATCH (e1:Entity)-[r:RELATED_TO]-(e2:Entity)
                    WHERE e1.name IN $entity_names AND e2.name IN $entity_names
                    RETURN e1.name as source, e2.name as target, r.type as rel_type, r.description as rel_desc
                    LIMIT 15
                """, entity_names=entity_names)
                
                relationships = []
                for record in result:
                    relationships.append({
                        'source': record['source'],
                        'target': record['target'],
                        'type': record['rel_type'],
                        'description': record['rel_desc']
                    })
            
            # Format graph context
            if relationships:
                graph_context_parts.append("\n📊 RELATED ENTITIES AND RELATIONSHIPS:")
                graph_context_parts.append("Entities found in context:")
                for name, ent_type, desc in list(chunk_entities)[:5]:  # Limit to 5 entities
                    graph_context_parts.append(f"  • {name} ({ent_type}): {desc[:50]}...")
                
                graph_context_parts.append("\nRelationships:")
                for rel in relationships[:5]:  # Limit to 5 relationships
                    graph_context_parts.append(f"  • {rel['source']} --{rel['type']}--> {rel['target']}")
                    if rel['description']:
                        graph_context_parts.append(f"    ({rel['description'][:50]}...)")
            
            return "\n".join(graph_context_parts)
            
        except Exception as e:
            print(f"⚠️  Graph context retrieval failed: {str(e)}")
            return ""
    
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
    
    def is_follow_up_response(self, query: str) -> bool:
        """
        Detect if user input is a follow-up response (yes/no/confirmation).
        
        Args:
            query: User input
            
        Returns:
            True if this is a follow-up, not a new query
        """
        normalized = query.lower().strip()
        
        # Follow-up patterns
        affirmative_patterns = [
            'yes', 'yeah', 'yep', 'sure', 'ok', 'okay', 'y',
            'please', 'go ahead', 'proceed', 'do it', 'generate',
            'yes please', 'yes, please', 'absolutely', 'confirm'
        ]
        
        negative_patterns = [
            'no', 'nope', 'nah', 'skip', 'n', 'not now', 
            'maybe later', 'no thanks', 'no, thanks'
        ]
        
        # Check if pending action exists AND input matches follow-up pattern
        if self.session_context.get("pending_action"):
            if normalized in affirmative_patterns or normalized in negative_patterns:
                return True
            # Also check for short responses that are likely follow-ups
            if len(normalized.split()) <= 3:
                return True
        
        return False
    
    def get_follow_up_intent(self, query: str) -> str:
        """
        Determine the intent of a follow-up response.
        
        Returns:
            'CONFIRM', 'DENY', or 'UNCLEAR'
        """
        normalized = query.lower().strip()
        
        affirmative = ['yes', 'yeah', 'yep', 'sure', 'ok', 'okay', 'y',
                       'please', 'go ahead', 'proceed', 'do it', 'generate',
                       'yes please', 'absolutely', 'confirm']
        
        negative = ['no', 'nope', 'nah', 'skip', 'n', 'not now', 
                    'maybe later', 'no thanks']
        
        if normalized in affirmative:
            return 'CONFIRM'
        elif normalized in negative:
            return 'DENY'
        else:
            return 'UNCLEAR'
    
    def handle_follow_up(self, query: str) -> Dict[str, Any]:
        """
        Handle follow-up responses without new vector search.
        Uses existing session context to continue the conversation.
        """
        intent = self.get_follow_up_intent(query)
        pending_action = self.session_context.get("pending_action")
        
        print(f"🔄 Follow-up detected: '{query}' → Intent: {intent}")
        print(f"   Pending action: {pending_action}")
        
        if pending_action == "AWAITING_TEST_CONFIRMATION":
            if intent == 'CONFIRM':
                return self.generate_test_cases_from_session()
            elif intent == 'DENY':
                self.session_context["pending_action"] = None
                return {
                    'answer': "Understood. Let me know if you have any other questions about the system.",
                    'sources': '',
                    'chunks': self.session_context.get("last_chunks", []),
                    'query': query,
                    'is_follow_up': True
                }
            else:
                return {
                    'answer': "I didn't quite understand. Would you like me to generate test cases for the user stories? Please respond with 'yes' or 'no'.",
                    'sources': '',
                    'chunks': [],
                    'query': query,
                    'is_follow_up': True
                }
        
        # Default: unclear pending action
        return {
            'answer': "I'm not sure what you're referring to. Could you please rephrase your question?",
            'sources': '',
            'chunks': [],
            'query': query,
            'is_follow_up': True
        }
    
    def generate_test_cases_from_session(self) -> Dict[str, Any]:
        """
        Generate test cases using the previously generated user stories.
        This method uses SESSION CONTEXT instead of new vector search.
        """
        print("🧪 Generating test cases from session context...")
        
        previous_response = self.session_context.get("last_response", "")
        previous_query = self.session_context.get("last_query", "")
        last_chunks = self.session_context.get("last_chunks", [])
        
        original_context = self.format_context(last_chunks)
        
        prompt = f"""You are a SENIOR TEST ANALYST.

PREVIOUS CONVERSATION:
======================
User asked: {previous_query}

Your previous response (containing Epics and User Stories):
{previous_response}

ORIGINAL APPLICATION KNOWLEDGE:
{original_context}

CURRENT USER REQUEST:
The user has confirmed they want TEST CASES generated for the user stories above.

YOUR TASK:
Generate comprehensive test cases ONLY for the user stories you previously created.

STRICT RULES:
1. Generate test cases ONLY from the user stories in your previous response
2. Do NOT introduce new functionality or assumptions
3. Be critical, defensive, and edge-case focused
4. Cover:
   • Positive scenarios
   • Negative scenarios  
   • Boundary conditions
   • Corner cases
   • Error handling
   • Applicable non-functional scenarios

FORMAT:
For each User Story, create test cases with:
- Test Case ID
- Description
- Pre-conditions
- Test Steps
- Expected Result
- Test Type (Positive/Negative/Boundary/Edge)

If a test case cannot be derived from the user story, explicitly state: 
"No explicit requirement to validate this scenario."

GENERATE TEST CASES:"""

        try:
            response = self.generation_model.generate_content(
                prompt,
                generation_config={
                    "max_output_tokens": 4096,
                    "temperature": 0.5,
                    "top_p": 0.8,
                }
            )
            answer = response.text
            
            # Update session context
            self.session_context["pending_action"] = None
            self.session_context["conversation_turns"].append({
                "role": "user",
                "content": "yes (generate test cases)"
            })
            self.session_context["conversation_turns"].append({
                "role": "assistant", 
                "content": answer
            })
            
            sources = self.format_sources(last_chunks)
            
            # Update last response for potential further follow-ups
            self.session_context["last_response"] = answer
            
            # Save session after follow-up
            self.save_session()
            
            # Store in history
            self.conversation_history.append({
                'timestamp': datetime.now(),
                'query': "Generate test cases (follow-up)",
                'answer': answer,
                'chunks_count': len(last_chunks)
            })
            
            return {
                'answer': answer,
                'sources': sources,
                'chunks': last_chunks,
                'query': "Generate test cases",
                'is_follow_up': True
            }
            
        except Exception as e:
            return {
                'answer': f"Failed to generate test cases: {str(e)}",
                'sources': '',
                'chunks': [],
                'query': "Generate test cases",
                'error': str(e)
            }
    
    def detect_pending_action(self, response: str) -> Optional[str]:
        """
        Detect if the LLM response contains a question requiring follow-up.
        Returns action type if follow-up expected, None otherwise.
        """
        test_patterns = [
            "would you like to generate",
            "would you like me to generate",
            "shall i generate test cases",
            "do you want test cases",
            "generate detailed test cases",
            "would you like to have test cases"
        ]
        
        response_lower = response.lower()
        
        for pattern in test_patterns:
            if pattern in response_lower:
                return "AWAITING_TEST_CONFIRMATION"
        
        return None
    
    def generate_answer(
        self, 
        query: str, 
        context: str,
        use_conversation_history: bool = True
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
        # Build conversation history for context
        conversation_context = ""
        if use_conversation_history and self.session_context.get("conversation_turns"):
            recent_turns = self.session_context["conversation_turns"][-6:]  # Last 3 exchanges
            conversation_context = "\n\nPREVIOUS CONVERSATION:\n"
            for turn in recent_turns:
                role = "User" if turn["role"] == "user" else "Assistant"
                content = turn["content"][:500] + "..." if len(turn["content"]) > 500 else turn["content"]
                conversation_context += f"{role}: {content}\n"
        
        # Build prompt
        prompt  = f"""You are a Senior Product Architect and Business Analyst.

You are provided with application knowledge retrieved from an existing system.
This knowledge is AUTHORITATIVE but may be PARTIAL.

Your responsibility is to:
1. Understand the USER INTENT
2. Determine whether the retrieved knowledge is sufficient
3. Respond strictly within documented boundaries unless explicitly asked to design or extend
{conversation_context}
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
    
    def answer_from_graph_objective(self, query: str) -> Dict[str, Any]:
        """
        Answer business-objective traceability questions strictly from the knowledge graph.
        """
        if not self.graph_manager:
            return {
                'answer': "Knowledge graph is not available.",
                'sources': '',
                'chunks': [],
                'query': query
            }

        with self.graph_manager.driver.session(
            database=self.graph_manager.neo4j_database
        ) as session:
            result = session.run("""
                MATCH (o:Objective)-[:SUPPORTED_BY]->(f:FunctionalRequirement)
                WHERE toLower(o.name) CONTAINS 'undervalued'
                RETURN o.name AS objective,
                       f.id AS fr_id,
                       f.name AS fr_name,
                       f.description AS fr_desc
            """)
            rows = list(result)

        if not rows:
            return {
                'answer': "No functional requirements are linked to this business objective in the knowledge graph.",
                'sources': '',
                'chunks': [],
                'query': query
            }

        lines = []
        lines.append("1. **Intent Classification:** GRAPH-BASED TRACEABILITY / EXPLANATION\n")
        lines.append(
            "2. **Coverage Assessment:** The knowledge graph contains explicit relationships "
            "linking the business objective to functional requirements.\n"
        )
        lines.append("3. **Answer / Design Output:**")

        for r in rows:
            lines.append(
                f"\n- **{r['fr_id']} {r['fr_name']}**: {r['fr_desc']}"
            )

        return {
            'answer': "\n".join(lines),
            'sources': '',
            'chunks': [],
            'query': query
        }
    
    def ask(
        self, 
        query: str,
        top_k: int = 5,
        show_context: bool = False
    ) -> Dict[str, Any]:

        # Follow-up handling (UNCHANGED)
        if self.is_follow_up_response(query):
            return self.handle_follow_up(query)

        # 🔥 GRAPH-FIRST ROUTING (STRICT & SAFE)
        if "business objective" in query.lower():
            return self.answer_from_graph_objective(query)

        print(f"\n💭 Query: {query}")
        print("🔍 Searching knowledge base...")

        query_embedding = self.generate_query_embedding(query)
        if not query_embedding:
            return {'error': 'Failed to generate query embedding'}

        chunks = self.search_relevant_chunks(query_embedding, top_k=top_k)

        # 🔥 KEY FIX: DO NOT BLOCK DESIGN QUESTIONS
        context = self.format_context(chunks)

        graph_context = self.get_graph_context(chunks)
        if graph_context:
            context += graph_context

        print("🤖 Generating answer...")
        answer = self.generate_answer(query, context)

        sources = self.format_sources(chunks)

        # session logic BELOW THIS LINE IS UNCHANGED
        self.session_context["last_query"] = query
        self.session_context["last_response"] = answer
        self.session_context["last_chunks"] = chunks
        self.session_context["conversation_turns"].append({
            "role": "user",
            "content": query
        })
        self.session_context["conversation_turns"].append({
            "role": "assistant",
            "content": answer
        })

        pending_action = self.detect_pending_action(answer)
        if pending_action:
            self.session_context["pending_action"] = pending_action

        self.save_session()

        return {
            'answer': answer,
            'sources': sources,
            'chunks': chunks,
            'query': query
        }
    
    def interactive_mode(self):
        """Run interactive chat session."""
        print("\n" + "=" * 70)
        print("💬 RAG CHATBOT - Interactive Mode (with Session Memory)")
        print("=" * 70)
        print("\nAsk questions about your PDF documents!")
        print("Commands:")
        print("  - Type your question to get an answer")
        print("  - 'yes'/'no' - Respond to follow-up questions")
        print("  - 'history' - Show conversation history")
        print("  - 'stats' - Show database statistics")
        print("  - 'session' - Show current session state")
        print("  - 'clear' - Clear session context")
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
                
                if query.lower() == 'clear':
                    self.clear_session()
                    continue
                
                if query.lower() == 'session':
                    self.show_session_state()
                    continue
                
                # Process query
                result = self.ask(query, show_context=False)
                
                if 'error' in result:
                    print(f"\n❌ {result['error']}")
                    continue
                
                # Display answer
                print(f"\n🤖 Assistant:\n{result['answer']}")
                print(result['sources'])
                
                # Hint about pending action
                if self.session_context.get("pending_action"):
                    print("\n💡 Tip: You can respond with 'yes' or 'no' to the question above.")
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {str(e)}")
    
    def clear_session(self):
        """Clear session context for a fresh start."""
        self.session_context = {
            "last_query": None,
            "last_response": None,
            "last_chunks": [],
            "pending_action": None,
            "conversation_turns": []
        }
        print("🧹 Session cleared - Starting fresh conversation")
    
    def show_session_state(self):
        """Display current session state for debugging."""
        print("\n" + "=" * 70)
        print("🔄 SESSION STATE")
        print("=" * 70)
        last_query = self.session_context.get('last_query')
        print(f"Last Query: {last_query[:50] + '...' if last_query and len(last_query) > 50 else last_query or 'None'}")
        print(f"Pending Action: {self.session_context.get('pending_action', 'None')}")
        print(f"Conversation Turns: {len(self.session_context.get('conversation_turns', []))}")
        print(f"Cached Chunks: {len(self.session_context.get('last_chunks', []))}")
        print("=" * 70)
    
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
    parser.add_argument(
        '--continue', '-c',
        dest='continue_session',
        action='store_true',
        help='Continue from previous session (load saved session state)'
    )
    parser.add_argument(
        '--new-session',
        action='store_true',
        help='Force start a new session (ignore any saved session)'
    )
    
    args = parser.parse_args()
    
    # Determine whether to load previous session
    load_session = args.continue_session and not args.new_session
    
    # Initialize chatbot
    chatbot = RAGChatbot(load_previous_session=load_session)
    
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
        
        # Show hint if pending action
        if chatbot.session_context.get("pending_action"):
            print("\n💡 Tip: Use --continue flag to respond with 'yes' or 'no':")
            print(f"   python rag_chatbot.py --query \"yes\" --continue")
        
        sys.exit(0)
    
    # Interactive mode
    chatbot.interactive_mode()


if __name__ == "__main__":
    main()
