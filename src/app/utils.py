import base64
from PIL import Image
import io

def file_to_base64(file) -> str:
    return base64.b64encode(file.read()).decode()
