from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from ultralytics import YOLO
import cv2
import numpy as np
import os
from src.utils import parse_card_name

app = FastAPI()



@app.get("/")
def root():
    return {"message": "Hello Azure!"}
# Load the trained model once at startup
model = YOLO("runs/detect/train3/weights/best.pt")

# Ensure predict folder exists
PREDICT_FOLDER = "runs/detect/predict"
os.makedirs(PREDICT_FOLDER, exist_ok=True)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Save uploaded file
    file_path = os.path.join(PREDICT_FOLDER, file.filename)
    contents = await file.read()
    with open(file_path, "wb") as f:
        f.write(contents)

    # Read image
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Run YOLO prediction
    results = model.predict(img)

    detections = []
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            card_name = model.names[cls]

            # Parse suit and value
            try:
                suit, value = parse_card_name(card_name)
            except Exception:
                suit, value = None, None

            detections.append({
                "card": card_name,
                "suit": suit,
                "value": value,
                "confidence": round(conf, 2),
                "bbox": {
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                    "width": round(x2 - x1, 2),
                    "height": round(y2 - y1, 2)
                }
            })

    # Save result image with bounding boxes
    result_img_path = os.path.join(PREDICT_FOLDER, f"result_{file.filename}")
    results[0].save(result_img_path)  # YOLOv8 automatically draws boxes

    return JSONResponse({
        "detections": detections,
        "result_image": result_img_path
    })
