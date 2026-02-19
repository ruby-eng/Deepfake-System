from fastapi import APIRouter, UploadFile, File, Form
import services
import os

router = APIRouter()
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@router.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    with open(path, "wb") as f:
        f.write(await file.read())
    return await services.analyze_image(file)

@router.post("/detect/video")
async def detect_video(file: UploadFile = File(...)):
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    with open(path, "wb") as f:
        f.write(await file.read())
    return await services.analyze_video(file)

@router.post("/detect/text")
async def detect_text(text: str = Form(...)):
    return await services.analyze_text(text)
