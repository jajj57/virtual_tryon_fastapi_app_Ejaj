import base64
import io
import os
import cv2
import numpy as np
import requests
import matplotlib.pyplot as plt
from PIL import Image
from inference_sdk import InferenceHTTPClient
from ultralytics import SAM

import os
from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient

load_dotenv()  # loads .env at runtime

api_key = os.getenv("ROBOFLOW_API_KEY")
if not api_key:
    raise RuntimeError("Missing ROBOFLOW_API_KEY. Put it in .env or export it before running.")

client = InferenceHTTPClient(
    api_url="https://infer.roboflow.com",  # or "https://detect.roboflow.com"
    api_key=api_key,
)


# ---- Constants ----
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")
SEGMIND_API_KEY = os.getenv("SEGMIND_API_KEY")
SEGMIND_ENDPOINT = os.getenv("SEGMIND_ENDPOINT", "https://api.segmind.com/v1/sdxl-inpaint")
MODEL_ID = "main-fashion-wmyfk/1"
SAM_MODEL_PATH = "sam2.1_b.pt"

# ---- Init clients ----
client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=ROBOFLOW_API_KEY
)

sam_model = SAM(SAM_MODEL_PATH)

# ---- Utils ----
def save_image_from_b64(image_b64, path):
    image_data = base64.b64decode(image_b64)
    with open(path, 'wb') as f:
        f.write(image_data)

def image_file_to_base64(image_path):
    with open(image_path, 'rb') as f:
        return base64.b64encode(f.read()).decode()

def extract_bboxes(predictions):
    return [
        [
            int(pred["x"] - pred["width"] / 2),
            int(pred["y"] - pred["height"] / 2),
            int(pred["x"] + pred["width"] / 2),
            int(pred["y"] + pred["height"] / 2)
        ]
        for pred in predictions
    ]

def save_binary_masks(segment_result, save_path):
    masks = segment_result[0].masks.data.cpu().numpy()
    for i, mask in enumerate(masks):
        binary_mask = (mask > 0.5).astype(np.uint8) * 255
        cv2.imwrite(save_path, binary_mask)
        return  # only first

# ---- Main Function ----
def run_virtual_tryon(image_b64: str, region: str, prompt: str) -> tuple[str, str]:
    """
    Input:
        image_b64: base64-encoded image from user upload
        region: "Upper" or "Lower"
        prompt: user text like "A green Jeans", "A Hawaiian shirt"

    Output:
        (result_image_b64, mask_image_b64)
    """

    # [1] Save uploaded image
    input_path = "/tmp/input.jpg"
    save_image_from_b64(image_b64, input_path)

    # [2] Run detection
    result = client.infer(input_path, model_id=MODEL_ID)
    region_classes = {
        "Upper": ["shirt", "jacket", "top"],
        "Lower": ["pants", "skirt"]
    }

    predictions = [
        pred for pred in result["predictions"]
        if pred["class"] in region_classes.get(region, [])
    ]

    if not predictions:
        raise ValueError(f"No matching clothing detected for region: {region}")

    bboxes = extract_bboxes(predictions)

    # [3] Run SAM2 segmentation
    segment_result = sam_model(input_path, bboxes=bboxes[0])
    mask_path = "/tmp/mask.png"
    save_binary_masks(segment_result, mask_path)

    # [4] Prepare API call
    data = {
        "image": image_file_to_base64(input_path),
        "mask": image_file_to_base64(mask_path),
        "prompt": prompt,
        "negative_prompt": "bad quality, painting, blur",
        "samples": 1,
        "scheduler": "DDIM",
        "num_inference_steps": 25,
        "guidance_scale": 7.5,
        "seed": 12467,
        "strength": 0.9,
        "base64": False
    }

    headers = {'x-api-key': SEGMIND_API_KEY}
    response = requests.post(SEGMIND_ENDPOINT, json=data, headers=headers)
    image = Image.open(io.BytesIO(response.content))

    # [5] Return base64 of result + mask
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    result_b64 = base64.b64encode(buffer.getvalue()).decode()
    mask_b64 = image_file_to_base64(mask_path)

    return result_b64, mask_b64

