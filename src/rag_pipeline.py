import logging
import os
from typing import List, Dict, Any
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import FlashrankRerank

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Retrieval-Augmented Generation (RAG) system for question answering
    using enterprise documents.
    """
    def __init__(self, vector_store: Chroma, all_docs: List[Any], llm_model: str = "gpt-3.5-turbo", use_local: bool = False, local_model: str = "llama3"):
        """
        Initializes the RAG System with Hybrid Search and Reranking.
        
        Args:
            vector_store: An initialized Chroma vector store to be used as a dense retriever.
            all_docs: The full list of chunked documents to initialize the BM25 sparse retriever.
            llm_model: The LLM model name to construct answers. Default is OpenAI's gpt-3.5-turbo.
            use_local: If True, uses a local Ollama model instead of OpenAI.
            local_model: The local Ollama model to use. Default is llama3.
        """
        load_dotenv()

        # 1. Initialize Dense Retriever (Chroma)
        # We retrieve more chunks than we need (e.g., k=10) because the reranker will filter them down
        logger.info("Initializing vector store dense retriever (k=10)")
        dense_retriever = vector_store.as_retriever(search_kwargs={"k": 10})
        
        # 2. Initialize Sparse Retriever (BM25 for exact keyword matching)
        logger.info("Initializing BM25 sparse retriever (k=10)")
        sparse_retriever = BM25Retriever.from_documents(all_docs)
        sparse_retriever.k = 10
        
        # 3. Create Hybrid Retriever (Ensemble of Dense + Sparse)
        # Weights: 50% vector similarity, 50% keyword similarity
        logger.info("Creating Hybrid Ensemble Retriever")
        ensemble_retriever = EnsembleRetriever(
            retrievers=[dense_retriever, sparse_retriever], 
            weights=[0.5, 0.5]
        )
        
        # 4. Add a Reranking layer (Flashrank)
        # This takes the combined top results and accurately scores them, returning the absolute best k=3
        logger.info("Initializing Flashrank Compressor (k=3)")
        compressor = FlashrankRerank(top_n=3)
        self.retriever = ContextualCompressionRetriever(
            base_compressor=compressor, 
            base_retriever=ensemble_retriever
        )
        
        # Initialize the LLM
        if use_local:
            logger.info(f"Initializing local LLM via Ollama ({local_model})")
            self.llm = ChatOllama(model=local_model, temperature=0)
        else:
            logger.info(f"Initializing LLM ({llm_model})")
            # Verify API key exists if using OpenAI
            if not os.getenv("OPENAI_API_KEY"):
                logger.warning("OPENAI_API_KEY environment variable is not set. The LLM will fail to authenticate.")
            self.llm = ChatOpenAI(model=llm_model, temperature=0)
        
        # Create the generation prompt
        self.prompt = self._create_prompt_template()
        
        # Build the LangChain runnable pipeline
        self.chain = self._build_chain()

    def _create_prompt_template(self) -> ChatPromptTemplate:
        """
        Creates a prompt constraint that instructs the LLM to ground its answers
        solely on the provided context retrieved from the documents, avoiding hallucinations.
        """
        template = """
        You are an intelligent assistant tasked with answering questions based on company earnings call transcripts.
        Use ONLY the provided context to answer the question. If you don't know the answer based on the context,
        say "I don't know based on the provided documents" and do NOT make up an answer.
        
        Whenever possible, cite your sources by mentioning the company and the date of the chunk.

        Context:
        {context}

        Question:
        {question}

        Answer:"""
        return ChatPromptTemplate.from_template(template)

    def _format_docs(self, docs: List[Any]) -> str:
        """
        Formats retrieved document chunks into a single string for the LLM context,
        while embedding metadata so the LLM can see the source references.
        """
        formatted_chunks = []
        for i, doc in enumerate(docs):
            source = f"[{doc.metadata.get('company', 'Unknown')}, {doc.metadata.get('date', 'Unknown')}]"
            content = doc.page_content
            formatted_chunks.append(f"Document {i+1} {source}:\n{content}\n")
            
        return "\n".join(formatted_chunks)

    def _build_chain(self):
        """
        Constructs the conversational retrieval chain linking the retriever, prompt formatting, and LLM via LCEL.
        """
        chain = (
            {"context": self.retriever | self._format_docs, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
        return chain

    def get_context_and_answer(self, query: str) -> Dict[str, Any]:
        """
        Takes a user query, retrieves relevant document chunks, and generates an answer,
        returning both the context used and the final answer.
        """
        logger.info(f"Processing query: '{query}'")
        
        # 1. Retrieve the context separately for verification/citations
        retrieved_docs = self.retriever.invoke(query)
        logger.info(f"Retrieved {len(retrieved_docs)} relevant chunks.")
        
        # 2. Ask the RAG pipeline to formulate an answer
        answer = self.chain.invoke(query)
        
        return {
            "query": query,
            "answer": answer,
            "source_documents": retrieved_docs
        }


if __name__ == "__main__":
    from vector_store import VectorStoreManager
    
    DB_PATH = "./db/chroma_db"
    
    # Load the vector store from disk
    vector_manager = VectorStoreManager(persist_directory=DB_PATH)
    try:
        vector_store = vector_manager.load_vector_store()
    except FileNotFoundError as e:
        logger.error(f"Error loading vector store: {e}")
        from document_ingestion import IngestionPipeline

        DATA_PATH = "data/wAIve_Q1_2024_limit.csv"

        pipeline = IngestionPipeline(file_path=DATA_PATH)
        docs = pipeline.run()
        
        vector_store = vector_manager.create_vector_store(docs)
    
    # Initialize the RAG pipeline
    rag = RAGPipeline(vector_store=vector_store, all_docs=docs)
    
    # Try a sample question
    query = "What did MarketAxess say about X-Pro use among their power users?"
    
    try:
        result = rag.get_context_and_answer(query)
        print(f"\nQ: {result['query']}")
        print(f"\nA: {result['answer']}")
        print("\n--- Sources ---")
        for idx, doc in enumerate(result['source_documents']):
            print(f"{idx+1}. {doc.metadata.get('company')} ({doc.metadata.get('date')}): {doc.metadata.get('symbol')} chunk index {doc.metadata.get('chunk_index')}")
    except Exception as e:
        logger.error(f"Execution failed, did you configure OPENAI_API_KEY? Error: {e}")
