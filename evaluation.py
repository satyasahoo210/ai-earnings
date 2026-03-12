import logging
from typing import Dict
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from src.cli import initialize_system

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class BasicEvaluator:
    """
    Evaluates the RAG pipeline by running test queries and checking retrieval relevance
    and generation grounding.
    """
    def __init__(self, rag_pipeline):
        self.rag = rag_pipeline
        
        # We define a few test queries where we know the rough topic exists in wAIve_Q1_2024_limit.csv
        self.test_cases = [
            {
                "query": "What did MarketAxess say about X-Pro use among their power users?",
                "expected_topic": "X-Pro",
                "expected_company": "MarketAxess Holdings Inc."
            },
            {
                "query": "Who did Lockheed Martin partner with for their AI and 5G initiatives?",
                "expected_topic": "NVIDIA and IBM",
                "expected_company": "Lockheed Martin Corporation"
            },
            {
                "query": "Where is Google building a facility that will require 800,000 tons of material?",
                "expected_topic": "Kansas City",
                "expected_company": "Martin Marietta Materials, Inc."
            },
            {
                "query": "How is Robinhood leveraging AI currently?",
                "expected_topic": "data science and product analytics",
                "expected_company": "Robinhood Markets, Inc."
            }
        ]

    def evaluate_retrieval_quality(self, result: Dict, expected_company: str) -> bool:
        """
        Heuristic: Is the expected company found in the metadata of the top retrieved chunks?
        """
        for doc in result.get('source_documents', []):
            if expected_company in doc.metadata.get('company', ''):
                return True
        return False

    def evaluate_generation_relevance(self, result: Dict, expected_topic: str) -> bool:
        """
        Heuristic: Does the LLM generated answer actually mention the expected topic phrase?
        """
        answer = result.get('answer', '').lower()
        if expected_topic.lower() in answer:
            return True
        return False

    def run_evaluation(self):
        """
        Runs the test cases through the RAG pipeline and prints a report.
        """
        logger.info("Starting Basic Evaluation...")
        
        results_log = []
        retrieval_success_count = 0
        generation_success_count = 0
        total_tests = len(self.test_cases)
        
        for idx, test in enumerate(self.test_cases):
            print(f"\n--- Test Case {idx + 1} ---")
            query = test["query"]
            print(f"Query: {query}")
            
            try:
                # 1. Run inference
                result = self.rag.get_context_and_answer(query)
                answer = result['answer']
                
                # 2. Evaluate Retrieval
                retrieval_passed = self.evaluate_retrieval_quality(result, test["expected_company"])
                if retrieval_passed:
                    retrieval_success_count += 1
                
                # 3. Evaluate Generation
                generation_passed = self.evaluate_generation_relevance(result, test["expected_topic"])
                if generation_passed:
                    generation_success_count += 1
                    
                print(f"Retrieval Pass: {'✅' if retrieval_passed else '❌'} (Expected chunk from {test['expected_company']})")
                print(f"Generation Pass: {'✅' if generation_passed else '❌'} (Expected topic: '{test['expected_topic']}')")
                print(f"Generated Answer: {answer}")
                
            except Exception as e:
                logger.error(f"Test case failed due to system error: {e}")
                
        # Final Summary
        print("\n================ EVALUATION SUMMARY ================")
        print(f"Retrieval Accuracy  : {retrieval_success_count} / {total_tests} ({(retrieval_success_count/total_tests)*100:.1f}%)")
        print(f"Generation Relevance: {generation_success_count} / {total_tests} ({(generation_success_count/total_tests)*100:.1f}%)")
        print("====================================================")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate the RAG Pipeline")
    parser.add_argument("--data", default="data/wAIve_Q1_2024_limit.csv", help="Path to the document dataset (CSV)")
    parser.add_argument("--db", default="./db/chroma_db", help="Local path for the ChromaDB storage")
    parser.add_argument("--dev", action="store_true", help="Use local Ollama model instead of OpenAI")
    parser.add_argument("--model", default="llama3", help="Which local Ollama model to use, only applies if --dev is used.")
    args = parser.parse_args()
    
    # Initialize system seamlessly using CLI utility
    rag_system = initialize_system(
        data_path=args.data,
        db_path=args.db,
        force_reingest=False,
        use_local=args.dev,
        local_model=args.model
    )
    
    evaluator = BasicEvaluator(rag_system)
    evaluator.run_evaluation()
