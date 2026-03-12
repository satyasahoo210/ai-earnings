import argparse
import sys
import os

from src.document_ingestion import IngestionPipeline
from src.vector_store import VectorStoreManager
from src.rag_pipeline import RAGPipeline
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))


def initialize_system(data_path: str, db_path: str, force_reingest: bool = False, llm_model: str = "gpt-3.5-turbo", use_local: bool = False, local_model: str = "llama3") -> RAGPipeline:
    """
    Initializes the end-to-end RAG system.
    """
    print("--- Initializing RAG System ---")
    vector_manager = VectorStoreManager(persist_directory=db_path)
    
    # Check if vector DB needs built
    if force_reingest or not os.path.exists(db_path) or not os.listdir(db_path):
        print(f"Ingesting documents from {data_path}...")
        pipeline = IngestionPipeline(file_path=data_path)
        docs = pipeline.run()
        
        print("Creating embeddings and vector store...")
        vector_store = vector_manager.create_vector_store(docs)
    else:
        print("Loading existing vector database and documents...")
        vector_store = vector_manager.load_vector_store()
        
        # For BM25 to work properly on load, we still need the original documents available.
        # Ideally, BM25 indices should be cached as well, but for simplicity we re-ingest the text.
        pipeline = IngestionPipeline(file_path=data_path)
        docs = pipeline.run()
        
    print("Initializing Hybrid Search LLM Pipeline...")
    rag = RAGPipeline(vector_store=vector_store, all_docs=docs, llm_model=llm_model, use_local=use_local, local_model=local_model)
    return rag

def interactive_loop(rag: RAGPipeline):
    """
    Starts an interactive CLI prompt to allow users to ask questions.
    """
    print("\n=======================================================")
    print("System Interface Ready! Type 'exit' or 'quit' to close.")
    print("=======================================================\n")
    
    while True:
        try:
            query = input("\n[Question]: ")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break
            
        if query.lower() in ['exit', 'quit']:
            break
            
        if not query.strip():
            continue
            
        print("\nThinking...")
        try:
            result = rag.get_context_and_answer(query)
            
            print("\n[Answer]:")
            print(result['answer'])
            
            print("\n[Sources Used]:")
            for idx, doc in enumerate(result['source_documents']):
                company = doc.metadata.get('company', 'Unknown')
                date = doc.metadata.get('date', 'Unknown')
                print(f"  {idx+1}. {company} (Date: {date}) - Chunk #{doc.metadata.get('chunk_index', '?')}")
        except Exception as e:
            print(f"\n[Error]: Could not generate an answer. Details: {e}")
            if "OPENAI_API_KEY" in str(e) or "authentication" in str(e).lower():
                print("Make sure you have exported your OPENAI_API_KEY environment variable.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the RAG Q&A System Interface")
    parser.add_argument("--data", default="data/wAIve_Q1_2024_limit.csv", help="Path to the document dataset (CSV)")
    parser.add_argument("--db", default="./db/chroma_db", help="Local path for the ChromaDB storage")
    parser.add_argument("--reingest", action="store_true", help="Force re-ingest documents into the vector store")
    parser.add_argument("--dev", action="store_true", help="Use local Ollama model (llama3 by default) instead of OpenAI")
    parser.add_argument("--model", default="llama3", help="Which local Ollama model to use, only applies if --dev is used.")
    args = parser.parse_args()
    
    rag_system = initialize_system(
        data_path=args.data,
        db_path=args.db,
        force_reingest=args.reingest,
        use_local=args.dev,
        local_model = args.model
    )
        
    interactive_loop(rag_system)
