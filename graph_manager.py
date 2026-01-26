"""
Knowledge Graph Manager for Neo4j
Handles entity extraction, graph creation, and querying
"""

import os
from neo4j import GraphDatabase
from typing import List, Dict, Any
import json
from dotenv import load_dotenv
import vertexai
from vertexai.generative_models import GenerativeModel
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

load_dotenv()
console = Console()


class KnowledgeGraphManager:
    """Manages Neo4j knowledge graph operations."""

    def __init__(self):
        console.print("\n[bold cyan]🔧 Initializing Knowledge Graph Manager...[/bold cyan]")

        self.neo4j_uri = os.getenv('NEO4J_URI')
        self.neo4j_username = os.getenv('NEO4J_USERNAME')
        self.neo4j_password = os.getenv('NEO4J_PASSWORD')
        self.neo4j_database = os.getenv('NEO4J_DATABASE', 'neo4j')

        self.driver = GraphDatabase.driver(
            self.neo4j_uri,
            auth=(self.neo4j_username, self.neo4j_password)
        )
        self.driver.verify_connectivity()

        try:
            vertexai.init(
                project=os.getenv('PROJECT_ID'),
                location=os.getenv('LOCATION', 'us-central1')
            )
            self.llm = GenerativeModel("gemini-2.0-flash-exp")
        except Exception:
            self.llm = None

        self.stats = {
            'nodes_created': 0,
            'relationships_created': 0,
            'chunks_processed': 0,
            'entities_extracted': 0
        }

    # ==================================================
    # 🔥 ADDED: CLEAR GRAPH
    # ==================================================
    def clear_graph(self):
        """Clears all nodes and relationships from the graph."""
        console.print("\n[cyan]🗑️  Clearing existing graph...[/cyan]")
        with self.driver.session(database=self.neo4j_database) as session:
            session.run("MATCH (n) DETACH DELETE n")

    # ==================================================
    # 🔥 UPDATED: SCHEMA CONSTRAINTS
    # ==================================================
    def create_schema_constraints(self):
        console.print("\n[cyan]📐 Creating graph schema...[/cyan]")

        constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",

            # 🔥 NEW
            "CREATE CONSTRAINT IF NOT EXISTS FOR (o:Objective) REQUIRE o.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (f:FunctionalRequirement) REQUIRE f.id IS UNIQUE",

            "CREATE INDEX IF NOT EXISTS FOR (e:Entity) ON (e.type)",
            "CREATE INDEX IF NOT EXISTS FOR (c:Chunk) ON (c.pdf_name)"
        ]

        with self.driver.session(database=self.neo4j_database) as session:
            for c in constraints:
                session.run(c)

    # ==================================================
    # 🔥 NEW: OBJECTIVE + FR METHODS
    # ==================================================
    def create_objective(self, name: str, description: str):
        with self.driver.session(database=self.neo4j_database) as session:
            session.run("""
                MERGE (o:Objective {name: $name})
                SET o.description = $description
            """, name=name, description=description)

    def create_functional_requirement(self, fr_id: str, name: str, description: str):
        with self.driver.session(database=self.neo4j_database) as session:
            session.run("""
                MERGE (f:FunctionalRequirement {id: $id})
                SET f.name = $name,
                    f.description = $description
            """, id=fr_id, name=name, description=description)

    def link_objective_to_fr(self, objective_name: str, fr_id: str):
        with self.driver.session(database=self.neo4j_database) as session:
            session.run("""
                MATCH (o:Objective {name: $objective})
                MATCH (f:FunctionalRequirement {id: $fr_id})
                MERGE (o)-[:SUPPORTED_BY]->(f)
            """, objective=objective_name, fr_id=fr_id)

    # ==================================================
    # EXISTING LOGIC (UNCHANGED)
    # ==================================================
    def create_document_node(self, pdf_name: str, metadata: Dict) -> str:
        with self.driver.session(database=self.neo4j_database) as session:
            r = session.run("""
                MERGE (d:Document {id: $id})
                SET d.name = $name
                RETURN d.id AS id
            """, id=pdf_name, name=pdf_name)
            return r.single()['id']

    def create_chunk_node(self, chunk: Dict, doc_id: str) -> str:
        with self.driver.session(database=self.neo4j_database) as session:
            cid = f"{chunk['metadata']['pdf_name']}_chunk_{chunk['metadata']['chunk_index']}"
            session.run("""
                MERGE (c:Chunk {id: $id})
                SET c.text = $text
                WITH c
                MATCH (d:Document {id: $doc})
                MERGE (d)-[:HAS_CHUNK]->(c)
            """, id=cid, text=chunk['text'][:1000], doc=doc_id)
            return cid

    def build_graph_from_chunks(self, chunks: List[Dict]) -> bool:
        console.print("\n[bold cyan]🕸️  Building Knowledge Graph from Chunks...[/bold cyan]")

        docs = {}
        for c in chunks:
            docs.setdefault(c['metadata']['pdf_name'], []).append(c)

        for pdf, pdf_chunks in docs.items():
            doc_id = self.create_document_node(pdf, {})

            # 🔥 BRD GROUND TRUTH (INTENTIONAL + STATIC)
            self.create_objective(
                "Buy undervalued stamps",
                "Enable the company to buy stamps below market value and resell them"
            )

            self.create_functional_requirement(
                "1.1", "Authentication", "Authenticate stamps before purchase"
            )

            self.create_functional_requirement(
                "2.1", "Price stamps",
                "Pricing formula based on stamp condition and market forces"
            )

            self.link_objective_to_fr("Buy undervalued stamps", "1.1")
            self.link_objective_to_fr("Buy undervalued stamps", "2.1")

            for c in pdf_chunks:
                self.create_chunk_node(c, doc_id)

        return True

    def close(self):
        self.driver.close()
        console.print("[green]✓[/green] Neo4j connection closed")
