import logging
from pathlib import Path
from typing import List, Dict, Union
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DocumentIngestor:
    """
    Class responsible for loading and cleaning document data.
    """
    def __init__(self, file_path: str, text_col: str = 'chunk'):
        self.file_path = Path(file_path)
        self.text_col = text_col

    def load_data(self) -> pd.DataFrame:
        """Loads data from CSV robustly, ensuring file existence."""
        if not self.file_path.exists():
            logger.error(f"File not found: {self.file_path}")
            raise FileNotFoundError(f"The path {self.file_path} does not exist.")
        
        try:
            logger.info(f"Loading dataset from: {self.file_path}")
            df = pd.read_csv(self.file_path)
            
            # Ensure the required column exists
            if self.text_col not in df.columns:
                raise ValueError(f"Required column '{self.text_col}' not found in the dataset.")
            
            # Drop rows with missing text material
            initial_count = len(df)
            df = df.dropna(subset=[self.text_col])
            dropped_count = initial_count - len(df)
            if dropped_count > 0:
                logger.warning(f"Dropped {dropped_count} rows with empty '{self.text_col}'.")
            
            return df
        except Exception as e:
            logger.error(f"Failed to load data from {self.file_path}: {e}")
            raise

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cleans text data by standardizing whitespace."""
        logger.info("Cleaning data...")
        # Basic cleaning: stripping and removing extra spaces
        df['clean_text'] = df[self.text_col].astype(str).str.strip()
        df['clean_text'] = df['clean_text'].replace(r'\s+', ' ', regex=True)
        logger.info(f"Successfully cleaned {len(df)} rows.")
        return df


class DocumentChunker:
    """
    Class responsible for chunking cleaned documents into context windows.
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )

    def extract_metadata(self, row: pd.Series) -> Dict[str, Union[str, pd.Timestamp]]:
        """Customizable metadata extraction rule based on the dataset."""
        return {
            "date": row.get('date'),
            "company": row.get('company'),
            "symbol": row.get('symbol'),
            "sector": row.get('sector'),
            "industry": row.get('industry')
        }

    def chunk_documents(self, df: pd.DataFrame) -> List[Document]:
        """Convert a dataframe of cleaned text into a list of Document chunks."""
        if 'clean_text' not in df.columns:
            logger.error("The dataframe is missing the 'clean_text' column. Run DocumentIngestor.clean_data first.")
            raise ValueError("Missing 'clean_text' column.")
            
        logger.info(f"Chunking {len(df)} documents with size={self.chunk_size}, overlap={self.chunk_overlap}...")
        documents = []
        
        for idx, row in df.iterrows():
            text = row['clean_text']
            # Skip empty text after cleaning
            if not text:
                continue
                
            metadata = self.extract_metadata(row)
            chunks = self.text_splitter.split_text(text)
            
            for i, chunk_text in enumerate(chunks):
                # Ensure each chunk gets its original contextual metadata, plus chunk location
                doc_metadata = metadata.copy()
                doc_metadata['chunk_index'] = i
                doc_metadata['source_row_index'] = idx
                
                doc = Document(page_content=chunk_text, metadata=doc_metadata)
                documents.append(doc)
                
        logger.info(f"Generated {len(documents)} document chunks.")
        return documents


class IngestionPipeline:
    """
    Orchestrates the data loading, cleaning, and chunking process.
    """
    def __init__(self, file_path: str):
        self.ingestor = DocumentIngestor(file_path=file_path)
        self.chunker = DocumentChunker()

    def run(self) -> List[Document]:
        """Executes the pipeline to return loaded, cleaned, and chunked documents."""
        try:
            logger.info("Starting document ingestion pipeline.")
            df = self.ingestor.load_data()
            df_cleaned = self.ingestor.clean_data(df)
            docs = self.chunker.chunk_documents(df_cleaned)
            logger.info("Document ingestion pipeline completed successfully.")
            return docs
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise


if __name__ == "__main__":
    DATA_PATH = "data/wAIve_Q1_2024_limit.csv"
    
    # Run the pipeline
    pipeline = IngestionPipeline(file_path=DATA_PATH)
    document_chunks = pipeline.run()
    
    # Print an example chunk for verification
    if document_chunks:
        print("\n--- Example Document Chunk ---")
        example = document_chunks[0]
        print(f"Metadata: {example.metadata}")
        print(f"Content Preview: {example.page_content[:200]}...\n")
