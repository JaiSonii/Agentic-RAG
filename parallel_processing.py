import os
import concurrent.futures
import ollama
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions

def describe_image_task(task_data):
    """Worker function to process a single image via Ollama."""
    index, image_filename = task_data
    print(f"Thread started for Image {index}...")
    
    try:
        response = ollama.chat(
            model='llava',
            messages=[{
                'role': 'user',
                'content': 'You are a data analyst. Describe this chart or image in detail. Extract any data points, percentages, numbers, or labels you see. Be concise but thorough.',
                'images': [image_filename]
            }]
        )
        description = response['message']['content'].strip()
        replacement_text = f"\n\n> **[Extracted Chart/Image Data]**\n> {description}\n\n"
        return index, replacement_text
    
    except Exception as e:
        print(f"Error on Image {index}: {e}")
        return index, "\n\n> **[Image description failed]**\n\n"

def extract_and_describe_parallel(pdf_path: str, output_md_path: str, max_threads: int = 2):
    print(f"Starting Docling extraction for: {pdf_path}")
    
    # 1. Configure and run Docling
    pipeline_options = PdfPipelineOptions()
    pipeline_options.generate_picture_images = True
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )
    
    doc = converter.convert(pdf_path).document
    markdown_text = doc.export_to_markdown()
    
    # 2. Extract and save all images first
    os.makedirs("extracted_images", exist_ok=True)
    image_tasks = []
    
    for i, picture in enumerate(doc.pictures):
        img = picture.get_image(doc)
        image_filename = f"extracted_images/image_{i}.png"
        img.save(image_filename)
        image_tasks.append((i, image_filename))
        
    print(f"Extracted {len(image_tasks)} images. Firing up thread pool with {max_threads} workers...")

    # 3. Process images concurrently
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_threads) as executor:
        # Map executes the function across the iterable concurrently
        for result in executor.map(describe_image_task, image_tasks):
            results.append(result)
            
    # 4. Sort results to maintain original document order
    results.sort(key=lambda x: x[0])
    
    # 5. Inject descriptions back into the Markdown sequentially
    for _, description_text in results:
        markdown_text = markdown_text.replace("", description_text, 1)
        
    # 6. Save the final file
    with open(output_md_path, "w", encoding="utf-8") as f:
        f.write(markdown_text)
        
    print(f"\nDone! Saved parallel-enriched markdown to: {output_md_path}")

if __name__ == "__main__":
    pdf_file = "State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf" 
    output_md = "cyber_security_report_enriched.md"
    
    # Keep max_threads low to avoid OOM errors on local GPUs
    extract_and_describe_parallel(pdf_file, output_md, max_threads=2)