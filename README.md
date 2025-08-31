# 🧥 Virtual Try-On Web App (FastAPI)
**Start the FastAPI server**
   (Required for Cursor-compatible structure)

   ```bash
   PYTHONPATH=src python -m uvicorn app.main:app --reload
   ```


This is a Python-based web application that performs **virtual clothing try-on** using AI. It allows users to upload an image, select a clothing region (upper/lower), enter a clothing prompt (like "a Hawaiian shirt"), and see the result in real time.

---

## 🚀 How to Run (Locally)

### 1. Python 3.10.x Required

If not already installed:
```bash
pyenv install 3.10.14
pyenv local 3.10.14
```

### 2. Setup Virtual Environment
```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment
```bash
cp .env.example .env
# Open .env and paste your Roboflow + Segmind API keys
```

### 5. Download SAM2 Model
> ⚠️ GitHub does not allow files larger than 100MB.  
> Please manually download `sam2.1_b.pt` from [Ultralytics SAM2 Releases](https://github.com/ultralytics/assets/releases) and place it in your project root folder.

### 6. Run the App
```bash
PYTHONPATH=src python -m uvicorn app.main:app --reload
```

---

## 🌐 Interface

- [http://localhost:8000](http://localhost:8000) → Upload image, choose region, enter prompt
- [http://localhost:8000/docs](http://localhost:8000/docs) → Swagger API Docs

---

## 💡 Prompt Examples

| Region | Prompt                |
|--------|------------------------|
| Upper  | A red floral jacket   |
| Lower  | A pair of ripped jeans|
| Upper  | A sleeveless denim top|

---

## 📁 Project Structure

```
.
├── public/                   # Frontend HTML upload form
├── src/
│   ├── app/                  # FastAPI backend
│   └── legacy/               # Inpainting pipeline
├── sam2.1_b.pt               # (Manually downloaded, not included)
├── .env.example              # API key template
├── requirements.txt
├── README.md
```

---

## 🧠 Tech Stack

- FastAPI
- Roboflow YOLOv8 (clothing detection)
- SAM2 (image segmentation)
- Segmind SDXL (AI inpainting)
- HTML + base64 UI

---

## 🙌 Acknowledgments

- [Roboflow](https://universe.roboflow.com/)
- [Ultralytics SAM2](https://docs.ultralytics.com/models/sam-2/)
- [Segmind](https://segmind.com/)
