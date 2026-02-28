from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions

class DoclingExtractor:
    """Handles core PDF parsing, table extraction, and page provenance."""
    
    def __init__(self):
        pipeline_options = PdfPipelineOptions()
        pipeline_options.generate_picture_images = True
        self.converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
        )

    def extract(self, pdf_path: str):
        print(f"Starting Docling extraction for: {pdf_path}")
        result = self.converter.convert(pdf_path)
        return result.document