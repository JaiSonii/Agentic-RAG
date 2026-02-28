from __future__ import annotations

import argparse

from .orchestrator import PipelineOrchestrator
from .vector_store import VectorStoreManager


def run_etl(pdf_path: str, vision_model: str = "llava", max_threads: int = 2) -> None:
    orchestrator = PipelineOrchestrator(
        vision_model=vision_model,
        max_threads=max_threads,
    )
    documents = orchestrator.run_pipeline(pdf_path)
    print(f"\n[ETL] Extracted {len(documents)} LangChain Document objects.")

    manager = VectorStoreManager()
    manager.ingest(documents)
    print("[ETL] Pipeline finished successfully.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the PDF → ChromaDB ETL pipeline")
    parser.add_argument("--pdf", required=True, help="Path to the source PDF file")
    parser.add_argument(
        "--vision-model",
        default="llava",
        help="Ollama vision model for image description (default: llava)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="Number of parallel threads for vision processing (default: 2)",
    )
    args = parser.parse_args()
    run_etl(args.pdf, vision_model=args.vision_model, max_threads=args.threads)


if __name__ == "__main__":
    main()