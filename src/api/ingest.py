import os
import shutil
from fastapi import APIRouter, UploadFile, File, BackgroundTasks, HTTPException
from src.etl.main import run_etl

router = APIRouter(prefix="/api", tags=["ingest"])

def process_and_cleanup(file_path: str):
    """Runs the ETL pipeline and cleans up the temporary PDF."""
    try:
        run_etl(pdf_path=file_path, vision_model="llava", max_threads=2)
    except Exception as e:
        print(f"[Ingest Error] Failed to process {file_path}: {e}")
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

@router.post("/ingest")
async def ingest_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """Upload a PDF document to be embedded and added to the knowledge base."""
    if not file.filename.lower().endswith(".pdf"): # type: ignore
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    os.makedirs("./temp_uploads", exist_ok=True)
    temp_file_path = f"./temp_uploads/{file.filename}"
    
    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    background_tasks.add_task(process_and_cleanup, temp_file_path)

    return {
        "status": "accepted",
        "message": f"'{file.filename}' is being processed in the background.",
    }