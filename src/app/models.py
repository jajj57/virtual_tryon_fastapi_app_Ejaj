from pydantic import BaseModel

class TryOnResponse(BaseModel):
    final_image_b64: str
    mask_image_b64: str
