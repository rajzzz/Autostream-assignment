import json
import os
from typing import List, Dict

from langchain_core.messages import SystemMessage
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Global variable to hold the vector store in memory
VECTOR_STORE = None

def get_vector_store():
    """
    Singleton to ensure we don't reload the database on every request.
    """
    global VECTOR_STORE
    if VECTOR_STORE is None:
        # Initialize Embeddings (using Gemini Flash's embedding model)
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        
        # Load local data
        if not os.path.exists("data/knowledge.json"):
            raise FileNotFoundError("data/knowledge.json not found!")
            
        with open("data/knowledge.json", "r") as f:
            data = json.load(f)
            
        # Convert JSON to LangChain Documents
        documents = []
        for item in data:
            # We combine fields into a single text block for easier retrieval
            content = f"Category: {item.get('category', '')}\n"
            content += f"Price: {item.get('price', '')}\n"
            content += f"Features: {', '.join(item.get('features', []))}\n"
            content += f"Policies: {item.get('content', '')}"
            
            documents.append(Document(page_content=content, metadata={"category": item.get("category")}))

        # Create Chroma Vector Store (Ephemeral/Memory for this assignment)
        # Note: In a real app, you might persist this to disk using 'persist_directory'
        VECTOR_STORE = Chroma.from_documents(
            documents=documents, 
            embedding=embeddings,
            collection_name="autostream_knowledge"
        )
        
    return VECTOR_STORE

