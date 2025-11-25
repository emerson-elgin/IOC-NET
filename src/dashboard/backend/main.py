from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Underwater AI Enhancement API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "Underwater AI Enhancement API"}

@app.post("/enhance")
async def enhance_image(file: UploadFile = File(...)):
    # TODO: Implement image enhancement endpoint
    return {"filename": file.filename, "status": "processing"}

@app.get("/health")
async def health():
    return {"status": "healthy"}