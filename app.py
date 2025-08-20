from flask import Flask, render_template, request, jsonify
import os
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import pickle
from typing import List, Dict
import re

app = Flask(__name__)


class DocumentChunker:
    """Handles document chunking for RAG"""

    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks"""
        # Clean and normalize text
        text = re.sub(r'\s+', ' ', text.strip())

        chunks = []
        start = 0

        while start < len(text):
            # Find end position
            end = start + self.chunk_size

            # If we're not at the end, try to break at word boundary
            if end < len(text):
                # Look for the last space within the chunk
                last_space = text.rfind(' ', start, end)
                if last_space > start:
                    end = last_space

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            # Move start position with overlap
            start = end - self.overlap

            # Prevent infinite loops
            if start >= len(text):
                break

        return chunks


class VectorStore:
    """Handles vector storage and retrieval using FAISS"""

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks = []
        self.embeddings = None

    def add_documents(self, chunks: List[str]):
        """Add document chunks to the vector store"""
        self.chunks.extend(chunks)

        # Generate embeddings
        chunk_embeddings = self.model.encode(chunks)

        if self.embeddings is None:
            self.embeddings = chunk_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, chunk_embeddings])

        # Create or update FAISS index
        if self.index is None:
            dimension = chunk_embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)  # Inner product for similarity

        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(chunk_embeddings)
        self.index.add(chunk_embeddings)

    def search(self, query: str, k: int = 3) -> List[Dict]:
        """Search for relevant chunks"""
        if self.index is None or len(self.chunks) == 0:
            return []

        # Encode query
        query_embedding = self.model.encode([query])
        faiss.normalize_L2(query_embedding)

        # Search
        scores, indices = self.index.search(query_embedding, min(k, len(self.chunks)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):
                results.append({
                    'text': self.chunks[idx],
                    'score': float(score)
                })

        return results

    def save(self, filepath: str):
        """Save vector store to disk"""
        data = {
            'chunks': self.chunks,
            'embeddings': self.embeddings
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)

        if self.index is not None:
            faiss.write_index(self.index, filepath + '.faiss')

    def load(self, filepath: str):
        """Load vector store from disk"""
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)

            self.chunks = data['chunks']
            self.embeddings = data['embeddings']

            if os.path.exists(filepath + '.faiss'):
                self.index = faiss.read_index(filepath + '.faiss')

            return True
        except:
            return False


class RAGChatbot:
    """Main RAG chatbot class"""

    def __init__(self):
        self.chunker = DocumentChunker()
        self.vector_store = VectorStore()
        self.knowledge_base = []

    def add_document(self, text: str):
        """Add a document to the knowledge base"""
        chunks = self.chunker.chunk_text(text)
        self.vector_store.add_documents(chunks)
        self.knowledge_base.append(text)

    def generate_response(self, query: str) -> Dict:
        """Generate response using RAG"""
        # Retrieve relevant chunks
        relevant_chunks = self.vector_store.search(query, k=3)

        if not relevant_chunks:
            return {
                'response': "I don't have enough information to answer that question. Please add some documents to my knowledge base.",
                'sources': []
            }

        # Create context from relevant chunks
        context = "\n\n".join([chunk['text'] for chunk in relevant_chunks])

        # Simple response generation (in a real implementation, you'd use an LLM here)
        response = self._generate_simple_response(query, context, relevant_chunks)

        return {
            'response': response,
            'sources': [{'text': chunk['text'][:200] + '...', 'score': chunk['score']}
                        for chunk in relevant_chunks]
        }

    def _generate_simple_response(self, query: str, context: str, chunks: List[Dict]) -> str:
        """Simple response generation (placeholder for actual LLM)"""
        # This is a simplified response generator
        # In a real implementation, you would send the query and context to an LLM

        best_chunk = max(chunks, key=lambda x: x['score'])

        return f"""Based on the information in my knowledge base:

{best_chunk['text'][:300]}...

This seems most relevant to your question: "{query}"

Note: This is a simplified response. In a production system, this would be generated by a language model using the retrieved context."""


# Initialize the chatbot
chatbot = RAGChatbot()

# Load existing knowledge base if available
if os.path.exists('knowledge_base.pkl'):
    chatbot.vector_store.load('knowledge_base.pkl')


@app.route('/')
def index():
    """Main chat interface"""
    return render_template('index.html')


@app.route('/chat', methods=['POST'])
def chat():
    """Handle chat messages"""
    data = request.get_json()
    query = data.get('message', '')

    if not query.strip():
        return jsonify({'error': 'Empty message'})

    # Generate response
    result = chatbot.generate_response(query)

    return jsonify(result)


@app.route('/add_document', methods=['POST'])
def add_document():
    """Add document to knowledge base"""
    data = request.get_json()
    document_text = data.get('text', '')

    if not document_text.strip():
        return jsonify({'error': 'Empty document'})

    # Add document to chatbot
    chatbot.add_document(document_text)

    # Save knowledge base
    chatbot.vector_store.save('knowledge_base.pkl')

    return jsonify({'message': 'Document added successfully'})


@app.route('/get_stats')
def get_stats():
    """Get chatbot statistics"""
    return jsonify({
        'total_chunks': len(chatbot.vector_store.chunks),
        'total_documents': len(chatbot.knowledge_base)
    })


if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)

    # Sample documents for testing
    sample_docs = [
        """
        RAG (Retrieval-Augmented Generation) is a powerful technique that combines information retrieval 
        with text generation. It works by first retrieving relevant documents or passages from a knowledge 
        base, then using that retrieved information to generate more accurate and informed responses.

        The key components of RAG include:
        1. Document chunking - breaking large documents into smaller, manageable pieces
        2. Vector embeddings - converting text chunks into numerical representations
        3. Vector database - storing and indexing embeddings for fast retrieval
        4. Retrieval system - finding the most relevant chunks for a given query
        5. Generation model - creating responses based on retrieved context
        """,
        """
        Document chunking is a crucial preprocessing step in RAG systems. It involves breaking down 
        large documents into smaller, coherent segments that can be independently processed and retrieved. 

        Common chunking strategies include:
        - Fixed-size chunking: Splitting text into chunks of predetermined character or token counts
        - Semantic chunking: Dividing text based on meaning and topic boundaries
        - Overlapping chunks: Creating chunks with shared content to maintain context
        - Hierarchical chunking: Using multiple levels of granularity

        The choice of chunking strategy significantly impacts the quality of retrieval and generation.
        """
    ]

    # Add sample documents if knowledge base is empty
    if len(chatbot.vector_store.chunks) == 0:
        for doc in sample_docs:
            chatbot.add_document(doc)
        chatbot.vector_store.save('knowledge_base.pkl')

    app.run(debug=True)