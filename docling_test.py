from docling.document_converter import DocumentConverter
import time

def extract_pdf_to_markdown(file_path: str, output_path: str):
    print(f"Starting extraction for: {file_path}")
    start_time = time.time()
    
    # Initialize the converter (this downloads local layout models on the first run)
    converter = DocumentConverter()
    
    # Run the conversion
    result = converter.convert(file_path)
    
    # Export the parsed document structure to Markdown
    markdown_output = result.document.export_to_markdown()
    
    # Save to disk
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(markdown_output)
        
    print(f"Extraction complete in {time.time() - start_time:.2f} seconds!")
    print(f"Saved to: {output_path}")

if __name__ == "__main__":
    # Point this to your local PDF
    pdf_file = "data.pdf" 
    output_md = "cyber_security_report.md"
    
    extract_pdf_to_markdown(pdf_file, output_md)