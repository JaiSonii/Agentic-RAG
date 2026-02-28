import os
import concurrent.futures
from typing import List, Tuple

from langchain_core.documents import Document

from .extractor import DoclingExtractor
from .vision import VisionAnalyzer


class PipelineOrchestrator:
    """Coordinates extraction, parallel vision analysis, and LangChain document assembly."""
    
    def __init__(self, vision_model: str = "llava", max_threads: int = 2):
        self.extractor = DoclingExtractor()
        self.vision_analyzer = VisionAnalyzer(model_name=vision_model)
        self.max_threads = max_threads

    def _process_image_task(self, task_data: Tuple[int, str, int]) -> Tuple[int, str, int]:
        """Worker function for the thread pool."""
        index, image_path, page_num = task_data
        print(f"Thread processing image {index} (Page {page_num})...")
        description = self.vision_analyzer.describe_image(image_path)
        return index, description, page_num

    def run_pipeline(self, pdf_path: str, output_image_dir: str = "extracted_images") -> List[Document]:
        doc = self.extractor.extract(pdf_path)
        os.makedirs(output_image_dir, exist_ok=True)
        
        langchain_docs = []
        image_tasks = []
        
        for i, (item, level) in enumerate(doc.iterate_items()):
            page_num = item.prov[0].page_no if item.prov else 0 # type: ignore[attr-defined]
            
            if item.label == "picture": # type: ignore[attr-defined]
                img = item.get_image(doc) # type: ignore[attr-defined]
                if img:
                    image_filename = os.path.join(output_image_dir, f"image_{i}.png")
                    img.save(image_filename)
                    image_tasks.append((i, image_filename, page_num))
            
            elif item.label == "table": # type: ignore[attr-defined]
                table_md = item.export_to_markdown() # type: ignore[attr-defined]
                langchain_docs.append(Document(
                    page_content=f"### Table (Source: Page {page_num})\n{table_md}",
                    metadata={"page": page_num, "type": "table", "element_index": i}
                ))
                
            else:
                text_content = getattr(item, "text", None)
                if text_content and text_content.strip():
                    langchain_docs.append(Document(
                        page_content=text_content,
                        metadata={"page": page_num, "type": "text", "element_index": i}
                    ))

        print(f"Extracted {len(image_tasks)} images. Initializing thread pool with {self.max_threads} workers...")
        processed_images = []
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_threads) as executor:
            for result in executor.map(self._process_image_task, image_tasks):
                processed_images.append(result)

        for index, description, page_num in processed_images:
            langchain_docs.append(Document(
                page_content=f"### Image/Chart Description (Source: Page {page_num})\n{description}",
                metadata={"page": page_num, "type": "image_description", "element_index": index}
            ))

        langchain_docs.sort(key=lambda x: x.metadata["element_index"])
        
        return langchain_docs

if __name__ == "__main__":
    orchestrator = PipelineOrchestrator(vision_model="llava", max_threads=2)
    documents = orchestrator.run_pipeline("data.pdf")
    
    print(f"Pipeline complete! Generated {len(documents)} LangChain Document objects.")
    print(f"Sample Document Metadata: {documents[0].metadata}")