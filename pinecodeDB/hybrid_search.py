#!/usr/bin/env python3
"""
Hybrid RAG Search - Vector Search + Structured Data Lookup

This combines:
1. Semantic vector search via Pinecone for general queries
2. Structured data lookup for exact numerical data (vacancy counts)
"""

import os
import json
import re
from typing import List, Dict, Any, Optional, Tuple
from vertexai.language_models import TextEmbeddingModel
import vertexai

# Set API key
os.environ['PINECONE_API_KEY'] = 'pcsk_5Ad2Kt_7T9fVQ5inDFceKgR7mASHXPAJ7BQSMZEWbkff2K2DUnazdm8VJNoR5Tpg3peSL2'

from pinecone_manager import PineconeManager

# Configuration
SERVICE_ACCOUNT_PATH = r"e:\research\gen-lang-client-0586546486-fabfa51373ae.json"
STRUCTURED_DATA_FILE = r"e:\research\chunking\structured_data_production.json"  # Using production structured data
PROJECT_ID = "gen-lang-client-0586546486"
LOCATION = "us-central1"

# Circle name variations for matching
CIRCLE_ALIASES = {
    'patna': 'PATNA',
    'mumbai': 'MUMBAI METRO',
    'mumbai metro': 'MUMBAI METRO',
    'delhi': 'NEW DELHI',
    'new delhi': 'NEW DELHI',
    'bangalore': 'BENGALURU',
    'bengaluru': 'BENGALURU',
    'chennai': 'CHENNAI',
    'kolkata': 'KOLKATA',
    'hyderabad': 'HYDERABAD',
    'ahmedabad': 'GANDHINAGAR',
    'gandhinagar': 'GANDHINAGAR',
    'lucknow': 'LUCKNOW',
    'jaipur': 'JAIPUR',
    'bhopal': 'BHOPAL',
    'chandigarh': 'CHANDIGARH',
    'guwahati': 'GUWAHATI',
    'bhubaneswar': 'BHUBANESHWAR',
    'bhubaneshwar': 'BHUBANESHWAR',
    'thiruvananthapuram': 'THIRUVANANTHAPURAM',
    'trivandrum': 'THIRUVANANTHAPURAM',
    'amaravati': 'AMARAVATI',
    'maharashtra': 'MAHARASHTRA',
}

def setup_vertex_ai():
    """Initialize Vertex AI with service account credentials."""
    os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = SERVICE_ACCOUNT_PATH
    vertexai.init(project=PROJECT_ID, location=LOCATION)

def load_structured_data() -> Dict[str, Any]:
    """Load structured vacancy data."""
    try:
        with open(STRUCTURED_DATA_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"⚠️  Could not load structured data: {e}")
        return {}

def extract_circle_from_query(query: str) -> Optional[str]:
    """Try to extract a circle name from the query."""
    query_lower = query.lower()
    for alias, circle in CIRCLE_ALIASES.items():
        if alias in query_lower:
            return circle
    return None

def extract_position_type(query: str) -> Optional[str]:
    """Extract position type from query."""
    query_lower = query.lower()
    # Check AVP first (before VP since "avp" contains patterns that might match "vp")
    if 'avp' in query_lower or ('rm' in query_lower and 'wealth' in query_lower and 'srm' not in query_lower):
        return 'avp_wealth_rm'
    elif 'vp' in query_lower or 'srm' in query_lower or 'vice president' in query_lower:
        return 'vp_wealth_srm'
    elif 'cre' in query_lower or 'customer' in query_lower or 'relationship executive' in query_lower:
        return 'customer_relationship_executive'
    elif 'total' in query_lower or 'all' in query_lower:
        return 'all'
    return None

def lookup_vacancy(structured_data: Dict, circle: str, position: Optional[str] = None) -> Dict[str, Any]:
    """Look up vacancy data from structured data."""
    vacancy_data = structured_data.get('vacancy_data', [])
    
    for record in vacancy_data:
        if record.get('circle', '').upper() == circle.upper():
            if position and position != 'all':
                return {
                    'circle': circle,
                    'position': position,
                    'count': record.get(position, 'N/A'),
                    'source': 'structured_data'
                }
            else:
                return {
                    'circle': circle,
                    'vp_wealth_srm': record.get('vp_wealth_srm'),
                    'avp_wealth_rm': record.get('avp_wealth_rm'),
                    'customer_relationship_executive': record.get('customer_relationship_executive'),
                    'source': 'structured_data'
                }
    return {}

def search_pinecone(query: str, model: TextEmbeddingModel, pm: PineconeManager, top_k: int = 5) -> List[Dict]:
    """Perform vector search in Pinecone."""
    # Generate query embedding
    embeddings_response = model.get_embeddings([query])
    query_embedding = embeddings_response[0].values
    
    # Search Pinecone
    results = pm.search_similar(query_embedding, top_k)
    return results

def hybrid_search(query: str, model: TextEmbeddingModel, pm: PineconeManager, 
                  structured_data: Dict, top_k: int = 5) -> Dict[str, Any]:
    """
    Perform hybrid search:
    1. First try structured data lookup for exact matches
    2. Then do vector search for context
    """
    response = {
        'query': query,
        'structured_answer': None,
        'vector_results': [],
        'recommended_answer': None
    }
    
    # Step 1: Try structured lookup
    circle = extract_circle_from_query(query)
    position = extract_position_type(query)
    
    if circle:
        lookup_result = lookup_vacancy(structured_data, circle, position)
        if lookup_result:
            response['structured_answer'] = lookup_result
            
            # Format recommended answer
            if position and position != 'all':
                position_name = {
                    'vp_wealth_srm': 'VP Wealth (SRM)',
                    'avp_wealth_rm': 'AVP Wealth (RM)',
                    'customer_relationship_executive': 'Customer Relationship Executive'
                }.get(position, position)
                response['recommended_answer'] = f"The number of {position_name} positions in {circle} is **{lookup_result['count']}**"
            else:
                response['recommended_answer'] = (
                    f"Vacancy data for {circle}:\n"
                    f"- VP Wealth (SRM): {lookup_result.get('vp_wealth_srm', 'N/A')}\n"
                    f"- AVP Wealth (RM): {lookup_result.get('avp_wealth_rm', 'N/A')}\n"
                    f"- Customer Relationship Executive: {lookup_result.get('customer_relationship_executive', 'N/A')}"
                )
    
    # Step 2: Vector search for context
    vector_results = search_pinecone(query, model, pm, top_k)
    response['vector_results'] = vector_results
    
    return response

def format_search_results(results: Dict[str, Any]) -> str:
    """Format search results for display."""
    output = []
    output.append("=" * 70)
    output.append(f"QUERY: {results['query']}")
    output.append("=" * 70)
    
    if results.get('recommended_answer'):
        output.append("\n📌 ANSWER (from structured data):")
        output.append("-" * 50)
        output.append(results['recommended_answer'])
    
    output.append("\n\n📚 SUPPORTING CONTEXT (from vector search):")
    output.append("-" * 50)
    
    for i, result in enumerate(results.get('vector_results', [])[:3], 1):
        score = result.get('score', 0)
        text = result.get('metadata', {}).get('text', '')[:300]
        chunk_id = result.get('id', '')
        output.append(f"\n[{i}] Score: {score:.4f} | Chunk: {chunk_id}")
        output.append(f"    {text}...")
    
    return "\n".join(output)

def main():
    """Main execution with test queries."""
    print("=" * 70)
    print("🔍 HYBRID RAG SEARCH - Vector + Structured Data")
    print("=" * 70)
    
    # Setup
    setup_vertex_ai()
    model = TextEmbeddingModel.from_pretrained("text-embedding-004")
    pm = PineconeManager()
    structured_data = load_structured_data()
    
    print(f"✅ Loaded structured data for {len(structured_data.get('vacancy_data', []))} circles")
    
    # Test queries
    test_queries = [
        "What is the VP Wealth (SRM) of Patna?",
        "How many AVP Wealth positions are available in Mumbai?",
        "What are the vacancy details for Bengaluru?",
        "What is the qualification for VP Wealth?",
        "What is the age limit for Customer Relationship Executive?"
    ]
    
    print("\n" + "=" * 70)
    print("RUNNING TEST QUERIES")
    print("=" * 70)
    
    for query in test_queries:
        print("\n")
        results = hybrid_search(query, model, pm, structured_data)
        print(format_search_results(results))
        print("\n" + "-" * 70)

if __name__ == "__main__":
    main()
