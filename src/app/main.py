
from fastapi import FastAPI,File, HTTPException, UploadFile
from pipeline.yolo import PIPELINE
from app.detection_pipe_stuff import LABELS,classes
from PIL import Image
import uvicorn 
import io
import torch 

def start_dev():
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)

app = FastAPI(
    title="EcoVision API",
    description="Backend API for EcoVision",
    version="1.0.0"
)

# pipelines 

detection_pipe = PIPELINE("yoloe-26s-seg.pt",
    classes,
    0.1,
    0.15,
    "openai/clip-vit-base-patch32",
    LABELS,
    device = "cuda" if torch.cuda.is_available() else "cpu"
    )

@app.get("/")
def home():
    return {
        "message": "Welcome to EcoVision API!",
        "status": "running"
    }


@app.post("/detections")
async def run_detection(image: UploadFile = File(...)):
    if not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")
    
    contents = await image.read()
    
    PIL_IMAGE = Image.open(io.BytesIO(contents))
    
    print("running main pipe line")
    # main pipeline inference 
    ans = detection_pipe.detect_image("src/pipeline/temp/bottle.jpeg",10)
    print("Yolo done!")
    if not ans:
        return {"message": "sorry no waste object detected in your image"}
    
    result = []
    for a in ans :
        img = Image.fromarray(a)
        material,desc = detection_pipe.clip_it(img)
        result.append({
            "material" : material[0],
            "confidence" : material[1],
            "desc": desc
        })
    return result
        
    
    
    

