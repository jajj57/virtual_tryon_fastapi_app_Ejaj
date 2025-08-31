from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from app.router import router

app = FastAPI()
app.include_router(router)
app.mount("/", StaticFiles(directory="public", html=True), name="static")
