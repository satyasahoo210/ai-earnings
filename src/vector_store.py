import logging
import os
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class VectorStoreManager:
    """
    Manages the creation, storage, and retrieval of document embeddings using ChromaDB.
    """
    def __init__(
        self, 
        persist_directory: str = "./db/chroma_db",
        model_name: str = "all-MiniLM-L6-v2",
        collection_name: str = "ai_earnings"
    ):
        """
        Initializes the VectorStoreManager.
        
        Args:
            persist_directory: Local directory to persist the vector database.
            model_name: The HuggingFace sentence-transformers model to use for embeddings.
            collection_name: Name of the collection in the vector database.
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        logger.info(f"Initializing embedding model: {model_name}")
        # Initialize the embedding model. This uses sentence-transformers under the hood.
        # "all-MiniLM-L6-v2" is lightweight and effective for general similarity search.
        self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
        
        # We will initialize the vector store later, either by loading or creating
        self.vector_store = None
        
        # Ensure the persist directory exists
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

    def create_vector_store(self, documents: List[Document]) -> Chroma:
        """
        Takes a list of LangChain Document objects, creates embeddings, 
        and stores them in a local ChromaDB instance.
        """
        logger.info(f"Creating vector store for {len(documents)} documents using ChromaDB...")
        
        try:
            self.vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=self.persist_directory,
                collection_name=self.collection_name
            )
            logger.info(f"Successfully created vector store at: {self.persist_directory}")
            return self.vector_store
        except Exception as e:
            logger.error(f"Failed to create vector store: {e}")
            raise

    def load_vector_store(self) -> Chroma:
        """
        Loads an existing vector store from disk.
        """
        if not os.path.exists(self.persist_directory) or not os.listdir(self.persist_directory):
            logger.warning(f"Vector store directory '{self.persist_directory}' is empty or does not exist.")
            raise FileNotFoundError(f"Vector store in path '{self.persist_directory}' does not exist.")
            
        logger.info(f"Loading vector store from: {self.persist_directory}")
        try:
            self.vector_store = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                collection_name=self.collection_name
            )
            logger.info("Successfully loaded vector store.")
            return self.vector_store
        except Exception as e:
            logger.error(f"Failed to load vector store: {e}")
            raise


if __name__ == "__main__":
    # Integration test with the Document Ingestion pipeline
    from document_ingestion import IngestionPipeline
    
    DATA_PATH = "data/wAIve_Q1_2024_limit.csv"
    DB_PATH = "./db/chroma_db"
    
    # 1. Run ingestion pipeline to get chunks
    pipeline = IngestionPipeline(file_path=DATA_PATH)
    docs = pipeline.run()
    
    # 2. Initialize the Vector Store Manager
    vector_manager = VectorStoreManager(persist_directory=DB_PATH)
    
    # 3. Create the vector store with the documents
    if docs:
        vector_store = vector_manager.create_vector_store(docs)
        
        # Print a quick test to see if similarity search works
        test_query = "What is X-Pro?"
        logger.info(f"Testing similarity search for query: '{test_query}'")
        
        results = vector_store.similarity_search(test_query, k=1)
        
        if results:
            print(f"\n--- Top Search Result for '{test_query}' ---")
            print(f"Metadata: {results[0].metadata}")
            print(f"Content: {results[0].page_content[:200]}...")
