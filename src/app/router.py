from fastapi import APIRouter, UploadFile, Form
from app.utils import file_to_base64
from app.models import TryOnResponse
from src.legacy.colab_pipeline import run_virtual_tryon

router = APIRouter()

@router.post("/tryon", response_model=TryOnResponse)
async def tryon(image: UploadFile, region: str = Form(...), prompt: str = Form(...)):
    image_b64 = file_to_base64(image.file)
    result_b64, mask_b64 = run_virtual_tryon(image_b64, region, prompt)
    return TryOnResponse(final_image_b64=result_b64, mask_image_b64=mask_b64)
