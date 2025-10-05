"""
Combined Knowledge Graph RAG + Streamlit Application
Run with: streamlit run streamlit_app4.py
"""

import streamlit as st
import networkx as nx
from typing import List, Dict, Tuple
from dataclasses import dataclass
import json
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime
import re
from collections import defaultdict


# ============================================================================
# KNOWLEDGE GRAPH IMPLEMENTATION
# ============================================================================

@dataclass
class Entity:
    """Represents an entity in the knowledge graph"""
    id: str
    type: str
    properties: Dict


@dataclass
class Relationship:
    """Represents a relationship between entities"""
    source: str
    target: str
    relation_type: str
    properties: Dict = None


class KnowledgeGraph:
    """Knowledge Graph implementation using NetworkX"""
    
    def __init__(self):
        self.graph = nx.MultiDiGraph()
        
    def add_entity(self, entity: Entity):
        """Add an entity node to the graph"""
        self.graph.add_node(
            entity.id,
            entity_type=entity.type,
            **entity.properties
        )
    
    def add_relationship(self, relationship: Relationship):
        """Add a relationship edge to the graph"""
        props = relationship.properties or {}
        self.graph.add_edge(
            relationship.source,
            relationship.target,
            relation_type=relationship.relation_type,
            **props
        )
    
    def get_entity(self, entity_id: str) -> Dict:
        """Retrieve entity information"""
        if entity_id in self.graph:
            return dict(self.graph.nodes[entity_id])
        return None
    
    def get_neighbors(self, entity_id: str, relation_type: str = None) -> List[Tuple[str, Dict]]:
        """Get neighboring entities with optional relation filtering"""
        neighbors = []
        if entity_id not in self.graph:
            return neighbors
            
        for neighbor in self.graph.neighbors(entity_id):
            edges = self.graph.get_edge_data(entity_id, neighbor)
            for edge_key, edge_data in edges.items():
                if relation_type is None or edge_data.get('relation_type') == relation_type:
                    neighbor_data = self.graph.nodes[neighbor]
                    neighbors.append((neighbor, dict(neighbor_data)))
        return neighbors
    
    def find_path(self, source: str, target: str, max_depth: int = 3) -> List[str]:
        """Find shortest path between two entities"""
        try:
            path = nx.shortest_path(self.graph, source, target)
            if len(path) <= max_depth + 1:
                return path
        except nx.NetworkXNoPath:
            pass
        return []
    
    def subgraph_around_entity(self, entity_id: str, hops: int = 2) -> nx.MultiDiGraph:
        """Extract subgraph around an entity within n hops"""
        if entity_id not in self.graph:
            return nx.MultiDiGraph()
        
        nodes_to_include = {entity_id}
        current_level = {entity_id}
        
        for hop in range(hops):
            next_level = set()
            for node in current_level:
                # Get outgoing neighbors (successors)
                neighbors = set(self.graph.successors(node))
                # Get incoming neighbors (predecessors)
                predecessors = set(self.graph.predecessors(node))
                # Combine both
                next_level.update(neighbors.union(predecessors))
            
            # Remove already visited nodes
            next_level = next_level - nodes_to_include
            # Add to nodes to include
            nodes_to_include.update(next_level)
            # Update current level for next iteration
            current_level = next_level
            
            # Stop if no new nodes found
            if not next_level:
                break
        
        # Create subgraph with all found nodes
        return self.graph.subgraph(nodes_to_include).copy()
    
    def to_dict(self) -> Dict:
        """Export graph to dictionary"""
        return nx.node_link_data(self.graph)
    
    def from_dict(self, data: Dict):
        """Import graph from dictionary"""
        self.graph = nx.node_link_graph(data, directed=True, multigraph=True)


class EntityExtractor:
    """Extract entities and relationships from text"""
    
    def __init__(self):
        pass
    
    def extract_entities_and_relations(self, text: str) -> Tuple[List[Entity], List[Relationship]]:
        """Extract entities and relationships from text"""
        entities = []
        relationships = []
        return entities, relationships


class KnowledgeGraphRAG:
    """RAG system using Knowledge Graph"""
    
    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg
        self.entity_extractor = EntityExtractor()
    
    def identify_entities_in_query(self, query: str) -> List[str]:
        """Identify entities mentioned in the query - FIXED VERSION"""
        entities_found = []
        query_lower = query.lower()
        
        entity_matches = []
        
        # First pass: Find entities by name
        for node in self.kg.graph.nodes():
            node_data = self.kg.graph.nodes[node]
            if 'name' not in node_data:
                continue
                
            name = node_data['name']
            name_lower = name.lower()
            
            if name_lower == query_lower:
                entity_matches.append((node, name, 100))
                continue
            
            if name_lower in query_lower:
                pattern = r'\b' + re.escape(name_lower) + r'\b'
                if re.search(pattern, query_lower):
                    entity_matches.append((node, name, 90))
                    continue
            
            if query_lower in name_lower:
                entity_matches.append((node, name, 70))
                continue
            
            name_words = set(w for w in name_lower.split() if len(w) > 2)
            query_words = set(w for w in query_lower.split() if len(w) > 2)
            
            if name_words and query_words:
                overlap = name_words.intersection(query_words)
                if overlap:
                    overlap_ratio = len(overlap) / len(name_words)
                    if overlap_ratio >= 0.5:
                        entity_matches.append((node, name, 50 + int(overlap_ratio * 20)))
        
        entity_matches.sort(key=lambda x: x[2], reverse=True)
        entities_found = [node_id for node_id, name, score in entity_matches if score >= 50]
        
        # Second pass: Check for entity types and properties mentioned in query
        query_keywords = {
            'chef': 'chef',
            'chefs': 'chef',
            'customer': 'customer',
            'customers': 'customer',
            'restaurant': 'restaurant',
            'restaurants': 'restaurant',
            'dish': 'dish',
            'dishes': 'dish',
            'food': 'dish',
            'dessert': 'dessert',
            'desserts': 'dessert',
            'location': 'location',
            'place': 'location',
            'country': 'location'
        }
        
        # Check for property-based queries (e.g., "vegetarian")
        property_keywords = {
            'vegetarian': ('dietary', 'Vegetarian'),
            'vegan': ('dietary', 'Vegan'),
        }
        
        # Look for property matches
        for keyword, (prop_name, prop_value) in property_keywords.items():
            if keyword in query_lower:
                for node in self.kg.graph.nodes():
                    node_data = self.kg.graph.nodes[node]
                    if node_data.get(prop_name) == prop_value and node not in entities_found:
                        entities_found.append(node)
                    elif prop_value.lower() in str(node_data.get(prop_name, '')).lower() and node not in entities_found:
                        entities_found.append(node)
        
        # Look for entity type matches
        for keyword, entity_type in query_keywords.items():
            if keyword in query_lower:
                # If we already have a named entity, find neighbors of the specified type
                if entities_found:
                    for found_entity in list(entities_found):
                        neighbors = list(self.kg.graph.successors(found_entity)) + list(self.kg.graph.predecessors(found_entity))
                        for neighbor in neighbors:
                            neighbor_data = self.kg.graph.nodes[neighbor]
                            if neighbor_data.get('entity_type') == entity_type and neighbor not in entities_found:
                                entities_found.append(neighbor)
                else:
                    # No named entity found, return all entities of this type
                    for node in self.kg.graph.nodes():
                        node_data = self.kg.graph.nodes[node]
                        if node_data.get('entity_type') == entity_type:
                            entities_found.append(node)
        
        return entities_found
    
    def retrieve_context_from_kg(self, query: str, max_hops: int = 2) -> Dict:
        """Retrieve relevant context from knowledge graph based on query"""
        query_entities = self.identify_entities_in_query(query)
        
        if not query_entities:
            return {
                "entities": [], 
                "subgraphs": [], 
                "nodes": [],
                "edges": [],
                "context": "No relevant entities found in the knowledge graph for this query."
            }
        
        all_nodes = set()
        all_edges = []
        
        for entity_id in query_entities:
            subgraph = self.kg.subgraph_around_entity(entity_id, hops=max_hops)
            
            # Add nodes from subgraph
            all_nodes.update(subgraph.nodes())
            
            # Get edges with full data - handle MultiDiGraph properly
            for u, v, key, data in subgraph.edges(keys=True, data=True):
                all_edges.append((u, v, data))
        
        # If no nodes found beyond the query entities, still include them
        if not all_nodes:
            all_nodes = set(query_entities)
        
        # Build context from the collected information
        context = self._build_context_from_subgraph(all_nodes, all_edges)
        
        return {
            "entities": query_entities,
            "nodes": list(all_nodes),
            "edges": all_edges,
            "context": context
        }
    
    def _build_context_from_subgraph(self, nodes: set, edges: List) -> str:
        """Convert subgraph into text context"""
        if not nodes:
            return "No entities found."
        
        context_parts = []
        
        nodes_by_type = {}
        for node in nodes:
            node_data = self.kg.get_entity(node)
            if node_data:
                entity_type = node_data.get('entity_type', 'Unknown')
                if entity_type not in nodes_by_type:
                    nodes_by_type[entity_type] = []
                nodes_by_type[entity_type].append((node, node_data))
        
        context_parts.append("=== ENTITIES ===\n")
        for entity_type, entities_list in sorted(nodes_by_type.items()):
            context_parts.append(f"{entity_type.upper()}S:")
            for node_id, node_data in entities_list:
                name = node_data.get('name', node_id)
                desc = node_data.get('description', '')
                
                properties = []
                for key, value in node_data.items():
                    if key not in ['name', 'description', 'entity_type'] and value:
                        properties.append(f"{key}: {value}")
                
                entity_info = f"  • {name}"
                if desc:
                    entity_info += f" - {desc}"
                if properties:
                    entity_info += f" [{', '.join(properties)}]"
                
                context_parts.append(entity_info)
            context_parts.append("")
        
        if not edges:
            context_parts.append("\n=== RELATIONSHIPS ===")
            context_parts.append("No relationships found in the retrieved subgraph.")
            return "\n".join(context_parts)
        
        context_parts.append("=== RELATIONSHIPS ===")
        
        unique_edges = {}
        for source, target, data in edges:
            key = (source, target, data.get('relation_type', 'related_to'))
            if key not in unique_edges:
                unique_edges[key] = data
        
        relationships_by_type = {}
        for (source, target, relation_type), data in unique_edges.items():
            if relation_type not in relationships_by_type:
                relationships_by_type[relation_type] = []
            relationships_by_type[relation_type].append((source, target, data))
        
        for relation_type, rels in sorted(relationships_by_type.items()):
            context_parts.append(f"\n{relation_type.upper().replace('_', ' ')}:")
            for source, target, data in rels:
                source_data = self.kg.get_entity(source)
                target_data = self.kg.get_entity(target)
                
                source_name = source_data.get('name', source) if source_data else source
                target_name = target_data.get('name', target) if target_data else target
                
                context_parts.append(f"  • {source_name} → {target_name}")
        
        return "\n".join(context_parts)
    
    def query(self, query: str, llm_function=None) -> str:
        """Complete RAG pipeline with Knowledge Graph"""
        kg_context = self.retrieve_context_from_kg(query)
        
        prompt = f"""Based on the following knowledge graph context, answer the question.

Context from Knowledge Graph:
{kg_context['context']}

Question: {query}

Answer:"""
        
        if llm_function:
            return llm_function(prompt)
        else:
            return f"Context retrieved. Pass to LLM:\n{prompt}"


def create_sample_knowledge_graph() -> KnowledgeGraph:
    """Create a sample knowledge graph for demonstration"""
    kg = KnowledgeGraph()
    
    entities = [
        Entity("pasta_palace", "restaurant", {
            "name": "Pasta Palace",
            "description": "Italian restaurant famous for handmade pasta",
            "cuisine": "Italian",
            "rating": 4.5
        }),
        Entity("mario_rossi", "chef", {
            "name": "Mario Rossi",
            "description": "Executive Chef with 20 years experience",
            "specialty": "Italian Cuisine"
        }),
        Entity("spaghetti_carbonara", "dish", {
            "name": "Spaghetti Carbonara",
            "description": "Classic Roman pasta with eggs, cheese, and guanciale",
            "price": 18,
            "dietary": "Contains eggs and pork"
        }),
        Entity("margherita_pizza", "dish", {
            "name": "Margherita Pizza",
            "description": "Traditional pizza with tomato, mozzarella, and basil",
            "price": 15,
            "dietary": "Vegetarian"
        }),
        Entity("tiramisu", "dessert", {
            "name": "Tiramisu",
            "description": "Classic Italian dessert with coffee-soaked ladyfingers",
            "price": 8,
            "dietary": "Contains alcohol and eggs"
        }),
        Entity("john_doe", "customer", {
            "name": "John Doe",
            "description": "Regular customer, vegetarian",
            "visits": 15,
            "preference": "Vegetarian"
        }),
        Entity("italy", "location", {
            "name": "Italy",
            "description": "European country, origin of Italian cuisine",
            "region": "Southern Europe"
        }),
    ]
    
    for entity in entities:
        kg.add_entity(entity)
    
    relationships = [
        Relationship("mario_rossi", "pasta_palace", "works_at"),
        Relationship("mario_rossi", "spaghetti_carbonara", "created"),
        Relationship("pasta_palace", "spaghetti_carbonara", "serves"),
        Relationship("pasta_palace", "margherita_pizza", "serves"),
        Relationship("pasta_palace", "tiramisu", "serves"),
        Relationship("john_doe", "pasta_palace", "visits"),
        Relationship("john_doe", "margherita_pizza", "loves"),
        Relationship("john_doe", "tiramisu", "ordered"),
        Relationship("spaghetti_carbonara", "italy", "originated_from"),
        Relationship("margherita_pizza", "italy", "originated_from"),
        Relationship("pasta_palace", "italy", "inspired_by"),
    ]
    
    for rel in relationships:
        kg.add_relationship(rel)
    
    return kg


def save_graph_to_json(kg: KnowledgeGraph, filename: str = None) -> str:
    """Save knowledge graph to JSON string"""
    graph_data = kg.to_dict()
    metadata = {
        "saved_at": datetime.now().isoformat(),
        "num_entities": kg.graph.number_of_nodes(),
        "num_relationships": kg.graph.number_of_edges()
    }
    
    export_data = {
        "metadata": metadata,
        "graph": graph_data
    }
    
    return json.dumps(export_data, indent=2)


def load_graph_from_json(json_string: str) -> KnowledgeGraph:
    """Load knowledge graph from JSON string"""
    data = json.loads(json_string)
    kg = KnowledgeGraph()
    kg.from_dict(data['graph'])
    return kg


st.set_page_config(
    page_title="Knowledge Graph RAG",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables"""
    if 'kg' not in st.session_state:
        st.session_state.kg = create_sample_knowledge_graph()
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = KnowledgeGraphRAG(st.session_state.kg)
    if 'query_history' not in st.session_state:
        st.session_state.query_history = []
    if 'saved_graphs' not in st.session_state:
        st.session_state.saved_graphs = {}
    if 'show_reset_confirm' not in st.session_state:
        st.session_state.show_reset_confirm = False
    if 'session_additions' not in st.session_state:
        st.session_state.session_additions = {'entities': [], 'relationships': []}
    if 'last_action' not in st.session_state:
        st.session_state.last_action = None


def visualize_knowledge_graph(kg: KnowledgeGraph, highlight_nodes: List[str] = None):
    """Create interactive visualization of the knowledge graph using Plotly"""
    G = kg.graph
    
    if G.number_of_nodes() == 0:
        st.warning("Graph is empty. Add some entities first!")
        return None
    
    pos = nx.spring_layout(G, k=2, iterations=50)
    
    edge_trace = []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        
        edge_data = G.get_edge_data(edge[0], edge[1])
        relation_type = list(edge_data.values())[0].get('relation_type', 'related')
        
        edge_trace.append(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode='lines',
                line=dict(width=2, color='#888'),
                hoverinfo='text',
                text=f"{edge[0]} → {relation_type} → {edge[1]}",
                showlegend=False
            )
        )
    
    node_x = []
    node_y = []
    node_text = []
    node_color = []
    node_size = []
    
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        
        node_data = G.nodes[node]
        name = node_data.get('name', node)
        entity_type = node_data.get('entity_type', 'Unknown')
        description = node_data.get('description', 'No description')
        
        node_text.append(f"<b>{name}</b><br>Type: {entity_type}<br>{description}")
        
        if highlight_nodes and node in highlight_nodes:
            node_color.append('#ff7f0e')
            node_size.append(30)
        else:
            node_color.append('#1f77b4')
            node_size.append(20)
    
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode='markers+text',
        text=[G.nodes[node].get('name', node) for node in G.nodes()],
        textposition="top center",
        hoverinfo='text',
        hovertext=node_text,
        marker=dict(
            size=node_size,
            color=node_color,
            line=dict(width=2, color='white')
        ),
        showlegend=False
    )
    
    fig = go.Figure(data=edge_trace + [node_trace])
    
    fig.update_layout(
        title="Knowledge Graph Visualization",
        showlegend=False,
        hovermode='closest',
        margin=dict(b=0, l=0, r=0, t=40),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=600,
        plot_bgcolor='white'
    )
    
    return fig


def main():
    """Main application"""
    initialize_session_state()
    
    st.markdown('<h1 class="main-header">🕸️ Knowledge Graph RAG System</h1>', unsafe_allow_html=True)
    
    with st.sidebar:
        st.header("⚙️ Navigation")
        
        page = st.radio(
            "Select Page",
            ["🏠 Home", "🔍 Query", "➕ Add Data", "💾 Save/Load"]
        )
        
        st.markdown("---")
        st.subheader("⚠️ Graph Management")
        
        if st.session_state.show_reset_confirm:
            st.warning("⚠️ Are you sure? This will reset to demo data!")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("✅ Yes, Reset", type="primary"):
                    st.session_state.kg = create_sample_knowledge_graph()
                    st.session_state.rag_system = KnowledgeGraphRAG(st.session_state.kg)
                    st.session_state.show_reset_confirm = False
                    st.success("✅ Graph reset!")
                    st.rerun()
            with col2:
                if st.button("❌ Cancel"):
                    st.session_state.show_reset_confirm = False
                    st.rerun()
        else:
            if st.button("🔄 Reset to Demo Graph"):
                st.session_state.show_reset_confirm = True
                st.rerun()
        
        st.markdown("---")
        st.markdown("### 📊 Quick Stats")
        st.metric("Entities", st.session_state.kg.graph.number_of_nodes())
        st.metric("Relationships", st.session_state.kg.graph.number_of_edges())
        
        session_total = (len(st.session_state.session_additions['entities']) + 
                        len(st.session_state.session_additions['relationships']))
        if session_total > 0:
            st.metric("🆕 Unsaved Changes", session_total, delta="Not saved yet", delta_color="inverse")
    
    if page == "🏠 Home":
        st.header("Welcome to Knowledge Graph RAG")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Entities", st.session_state.kg.graph.number_of_nodes())
        with col2:
            st.metric("Total Relationships", st.session_state.kg.graph.number_of_edges())
        with col3:
            entity_types = set(data.get('entity_type', 'Unknown') 
                             for _, data in st.session_state.kg.graph.nodes(data=True))
            st.metric("Entity Types", len(entity_types))
        
        st.markdown("---")
        fig = visualize_knowledge_graph(st.session_state.kg)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        
    elif page == "🔍 Query":
        st.header("Query Knowledge Graph")
        
        st.markdown("""
        💡 **Query Tips:**
        - Mention entity names directly (e.g., "Pasta Palace", "Mario Rossi")
        - Ask about relationships (e.g., "Who works at...", "What does... serve?")
        - Use Max Hops to control how far to search (1-3)
        """)
        
        query = st.text_input(
            "Enter your question:",
            placeholder="e.g., What does Pasta Palace serve?"
        )
        
        col1, col2 = st.columns([1, 3])
        with col1:
            max_hops = st.selectbox("Max Hops", [1, 2, 3], index=1)
        with col2:
            st.info(f"**Max Hops = {max_hops}**: Will search up to {max_hops} connections away from found entities")
        
        if st.button("🔍 Search", type="primary"):
            if query:
                with st.spinner("Searching knowledge graph..."):
                    result = st.session_state.rag_system.retrieve_context_from_kg(query, max_hops=max_hops)
                    
                    st.markdown("---")
                    st.subheader("📊 Search Results")
                    
                    if result['entities']:
                        st.success(f"✅ Found {len(result['entities'])} matching entit{'y' if len(result['entities']) == 1 else 'ies'}")
                        
                        col1, col2 = st.columns([2, 1])
                        
                        with col1:
                            st.markdown("**🎯 Matched Entities:**")
                            for entity_id in result['entities']:
                                entity_data = st.session_state.kg.get_entity(entity_id)
                                if entity_data:
                                    name = entity_data.get('name', entity_id)
                                    entity_type = entity_data.get('entity_type', 'Unknown')
                                    desc = entity_data.get('description', 'No description')
                                    st.markdown(f"- **{name}** ({entity_type}): {desc}")
                        
                        with col2:
                            st.metric("Total Nodes Retrieved", len(result['nodes']))
                            st.metric("Total Relationships", len(result.get('edges', [])))
                        
                        st.markdown("---")
                        st.markdown("**📈 Knowledge Graph Visualization:**")
                        fig = visualize_knowledge_graph(
                            st.session_state.rag_system.kg, 
                            highlight_nodes=result['entities']
                        )
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)
                        
                        st.markdown("---")
                        st.markdown("**📋 Retrieved Context:**")
                        st.text_area("Context (ready for LLM)", result['context'], height=300)
                        
                        st.markdown("---")
                        st.info("💡 **Production Tip**: In a real system, this context would be passed to an LLM (GPT-4, Claude, etc.) to generate a natural language answer.")
                    
                    else:
                        st.warning("⚠️ No matching entities found in the knowledge graph")
                        st.info(f"**Query:** {query}\n\n**Suggestion:** Try mentioning entity names directly")
                        
                        with st.expander("📚 Available Entities in Knowledge Graph"):
                            all_entities = []
                            for node in st.session_state.kg.graph.nodes():
                                node_data = st.session_state.kg.graph.nodes[node]
                                entity_type = node_data.get('entity_type', 'Unknown')
                                name = node_data.get('name', node)
                                all_entities.append((entity_type, name))
                            
                            entities_by_type = defaultdict(list)
                            for entity_type, name in all_entities:
                                entities_by_type[entity_type].append(name)
                            
                            st.markdown("**You can ask about these entities:**")
                            for entity_type in sorted(entities_by_type.keys()):
                                st.markdown(f"\n**{entity_type.capitalize()}s:**")
                                for entity in sorted(entities_by_type[entity_type]):
                                    st.markdown(f"  • {entity}")
            else:
                st.warning("⚠️ Please enter a query")
                
    elif page == "➕ Add Data":
        st.header("Add Data to Knowledge Graph")
        
        if st.session_state.last_action:
            st.success(f"✅ {st.session_state.last_action}")
            st.session_state.last_action = None
        
        if st.session_state.session_additions['entities'] or st.session_state.session_additions['relationships']:
            with st.expander("📋 Session Additions (Not Saved Yet)", expanded=True):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**🆕 Entities Added This Session:**")
                    if st.session_state.session_additions['entities']:
                        for entity in st.session_state.session_additions['entities']:
                            st.markdown(f"- **{entity['name']}** ({entity['type']}) - `{entity['id']}`")
                    else:
                        st.info("No entities added yet")
                
                with col2:
                    st.markdown("**🔗 Relationships Added This Session:**")
                    if st.session_state.session_additions['relationships']:
                        for rel in st.session_state.session_additions['relationships']:
                            st.markdown(f"- {rel['source']} → **{rel['type']}** → {rel['target']}")
                    else:
                        st.info("No relationships added yet")
                
                st.markdown("---")
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("Entities", len(st.session_state.session_additions['entities']))
                with col_b:
                    st.metric("Relationships", len(st.session_state.session_additions['relationships']))
                with col_c:
                    if st.button("🗑️ Clear Session List"):
                        st.session_state.session_additions = {'entities': [], 'relationships': []}
                        st.rerun()
                
                st.info("💡 **Tip**: Go to '💾 Save/Load' page to permanently save these additions!")
        
        tab1, tab2 = st.tabs(["Add Entity", "Add Relationship"])
        
        with tab1:
            with st.form("add_entity"):
                st.markdown("### ➕ Add New Entity")
                col1, col2 = st.columns(2)
                with col1:
                    entity_id = st.text_input("Entity ID*", placeholder="unique_id")
                    entity_name = st.text_input("Entity Name*", placeholder="Display Name")
                with col2:
                    entity_type = st.text_input("Entity Type", placeholder="e.g., person, company")
                    entity_description = st.text_area("Description", placeholder="Brief description")
                
                if st.form_submit_button("➕ Add Entity", type="primary"):
                    if entity_id and entity_name:
                        if entity_id in st.session_state.kg.graph.nodes():
                            st.error(f"❌ Entity with ID '{entity_id}' already exists!")
                        else:
                            entity = Entity(
                                id=entity_id,
                                type=entity_type or "generic",
                                properties={"name": entity_name, "description": entity_description}
                            )
                            st.session_state.kg.add_entity(entity)
                            
                            st.session_state.session_additions['entities'].append({
                                'id': entity_id,
                                'name': entity_name,
                                'type': entity_type or "generic",
                                'timestamp': datetime.now().strftime("%H:%M:%S")
                            })
                            
                            st.session_state.last_action = f"Successfully added entity: **{entity_name}** (ID: {entity_id})"
                            st.rerun()
                    else:
                        st.error("❌ Please provide both Entity ID and Name (marked with *)")
        
        with tab2:
            entity_ids = list(st.session_state.kg.graph.nodes())
            
            if len(entity_ids) < 2:
                st.warning("⚠️ You need at least 2 entities to create a relationship. Please add entities first.")
            else:
                entity_names = [st.session_state.kg.graph.nodes[n].get('name', n) for n in entity_ids]
                entity_map = dict(zip(entity_names, entity_ids))
                
                with st.form("add_relationship"):
                    st.markdown("### 🔗 Add New Relationship")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        source_name = st.selectbox("Source Entity*", entity_names)
                    with col2:
                        relation = st.text_input("Relationship Type*", placeholder="e.g., created, works_at")
                    with col3:
                        target_name = st.selectbox("Target Entity*", entity_names)
                    
                    st.markdown("**Preview**: `" + f"{source_name} → {relation or '???'} → {target_name}" + "`")
                    
                    if st.form_submit_button("🔗 Add Relationship", type="primary"):
                        if source_name and target_name and relation:
                            if source_name == target_name:
                                st.error("❌ Source and Target must be different entities!")
                            else:
                                rel = Relationship(
                                    source=entity_map[source_name],
                                    target=entity_map[target_name],
                                    relation_type=relation
                                )
                                st.session_state.kg.add_relationship(rel)
                                
                                st.session_state.session_additions['relationships'].append({
                                    'source': source_name,
                                    'target': target_name,
                                    'type': relation,
                                    'timestamp': datetime.now().strftime("%H:%M:%S")
                                })
                                
                                st.session_state.last_action = f"Successfully added relationship: **{source_name}** → {relation} → **{target_name}**"
                                st.rerun()
                        else:
                            st.error("❌ Please fill all required fields (marked with *)")
    
    elif page == "💾 Save/Load":
        st.header("Save & Load Knowledge Graph")
        
        if st.session_state.session_additions['entities'] or st.session_state.session_additions['relationships']:
            st.warning(f"⚠️ You have **{len(st.session_state.session_additions['entities'])} entities** and **{len(st.session_state.session_additions['relationships'])} relationships** added in this session that are NOT saved yet!")
        
        tab1, tab2, tab3, tab4 = st.tabs(["💾 Save Current", "📁 Load Saved", "📤 Export/Import", "📋 Session Review"])
        
        with tab1:
            st.subheader("Save Current Graph")
            
            save_name = st.text_input("Save Name", placeholder="my_knowledge_graph")
            
            if st.button("💾 Save Graph", type="primary"):
                if save_name:
                    json_data = save_graph_to_json(st.session_state.kg)
                    st.session_state.saved_graphs[save_name] = {
                        "data": json_data,
                        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "num_entities": st.session_state.kg.graph.number_of_nodes(),
                        "num_relationships": st.session_state.kg.graph.number_of_edges()
                    }
                    
                    st.session_state.session_additions = {'entities': [], 'relationships': []}
                    
                    st.success(f"✅ Graph saved as '{save_name}'! Session additions cleared.")
                    st.rerun()
                else:
                    st.error("Please provide a name for your graph")
        
        with tab2:
            st.subheader("Load Saved Graph")
            
            if st.session_state.saved_graphs:
                for name, info in st.session_state.saved_graphs.items():
                    with st.expander(f"📊 {name}"):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write(f"**Saved**: {info['saved_at']}")
                            st.write(f"**Entities**: {info['num_entities']}")
                            st.write(f"**Relationships**: {info['num_relationships']}")
                        with col2:
                            if st.button(f"📁 Load", key=f"load_{name}"):
                                st.session_state.kg = load_graph_from_json(info['data'])
                                st.session_state.rag_system = KnowledgeGraphRAG(st.session_state.kg)
                                
                                st.session_state.session_additions = {'entities': [], 'relationships': []}
                                
                                st.success(f"✅ Loaded '{name}'!")
                                st.rerun()
                            if st.button(f"🗑️ Delete", key=f"del_{name}"):
                                del st.session_state.saved_graphs[name]
                                st.success(f"Deleted '{name}'")
                                st.rerun()
            else:
                st.info("No saved graphs yet. Save your current graph in the 'Save Current' tab.")
        
        with tab3:
            st.subheader("Export to File")
            
            json_export = save_graph_to_json(st.session_state.kg)
            st.download_button(
                label="📥 Download as JSON",
                data=json_export,
                file_name=f"knowledge_graph_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )
            
            st.markdown("---")
            st.subheader("Import from File")
            
            uploaded_file = st.file_uploader("Upload JSON file", type=['json'])
            if uploaded_file:
                try:
                    json_string = uploaded_file.read().decode('utf-8')
                    st.session_state.kg = load_graph_from_json(json_string)
                    st.session_state.rag_system = KnowledgeGraphRAG(st.session_state.kg)
                    
                    st.session_state.session_additions = {'entities': [], 'relationships': []}
                    
                    st.success("✅ Graph imported successfully!")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error importing graph: {str(e)}")
        
        with tab4:
            st.subheader("📋 Detailed Session Review")
            
            if not st.session_state.session_additions['entities'] and not st.session_state.session_additions['relationships']:
                st.info("✨ No additions in this session. All changes have been saved or cleared.")
            else:
                st.markdown("### 🆕 Entities Added This Session")
                if st.session_state.session_additions['entities']:
                    entities_df = pd.DataFrame(st.session_state.session_additions['entities'])
                    st.dataframe(entities_df, use_container_width=True)
                else:
                    st.info("No entities added in this session")
                
                st.markdown("---")
                st.markdown("### 🔗 Relationships Added This Session")
                if st.session_state.session_additions['relationships']:
                    relationships_df = pd.DataFrame(st.session_state.session_additions['relationships'])
                    st.dataframe(relationships_df, use_container_width=True)
                else:
                    st.info("No relationships added in this session")
                
                st.markdown("---")
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("💾 Save All Changes Now", type="primary"):
                        st.info("👆 Go to 'Save Current' tab to save with a name")
                with col2:
                    if st.button("🗑️ Discard All Session Changes", type="secondary"):
                        if st.button("⚠️ Confirm Discard", type="secondary"):
                            st.session_state.session_additions = {'entities': [], 'relationships': []}
                            st.success("Session changes discarded")
                            st.rerun()


if __name__ == "__main__":
    main()