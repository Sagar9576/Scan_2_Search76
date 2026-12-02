import os
import sys
from pathlib import Path

# Add project root to sys.path
base_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(base_dir))

from app.config import settings
from app.pipeline.orchestrator import PipelineOrchestrator
from app.search.hybrid_search import HybridSearchEngine
from app.database.connection import init_db

def main():
    print("=== Document Intelligence Pipeline Self-Verification ===")
    init_db()
    
    sample_pdf = base_dir / "samples" / "sample_invoice.pdf"
    if not sample_pdf.exists():
        print("Generating sample PDF...")
        from samples.generate_sample import generate_sample_pdf
        generate_sample_pdf()

    print(f"Ingesting sample document: {sample_pdf.name}...")
    orchestrator = PipelineOrchestrator()
    result = orchestrator.process_file(str(sample_pdf))

    print("\n--- Pipeline Execution Summary ---")
    print(f"Document ID: {result['document_id']}")
    print(f"Pages: {result['page_count']}")
    print(f"Overall Reliability: {result['overall_reliability']} (Score: {result['reliability_score']})")
    print(f"Reprocessed: {result['was_reprocessed']}")
    print(f"Processing Time: {result['processing_time_ms']} ms")

    page1 = result["pages"][0]
    print(f"Blocks extracted: {len(page1['blocks'])}")
    print(f"Tables extracted: {len(page1['tables'])}")
    print(f"Key-Value pairs extracted: {len(page1['key_values'])}")

    print("\n--- Extracted Key-Values Sample ---")
    for kv in page1["key_values"][:4]:
        print(f"  • {kv['key']}: {kv['value']} (conf: {kv['confidence']})")

    print("\n--- Reliability Analyzer Factors ---")
    factors = result["reliability_reports"][0]["factors"]
    for k, v in factors.items():
        print(f"  • {k}: {v}")

    print("\n--- Indexing to FAISS & Testing Hybrid Search ---")
    search_engine = HybridSearchEngine()
    search_engine.index_document_result(result)
    
    query = "Total Amount Due Net 30 CyberCorp"
    search_res = search_engine.search(query=query, top_k=3, mode="hybrid")
    print(f"Query: '{query}' returned {search_res.total_hits} hits:")
    for hit in search_res.results:
        print(f"  [{hit.block_type}] (Score: {hit.score}) -> {hit.text[:80]}...")

    print("\n[SUCCESS] Pipeline completed verification cleanly with zero errors!")

if __name__ == "__main__":
    main()
