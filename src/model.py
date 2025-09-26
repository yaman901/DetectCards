from ultralytics import YOLO

class CardDetector:
    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)

    def train(self, dataset_yaml, epochs=10, imgsz=320):
        """Train YOLOv8 on your card dataset"""
        self.model.train(data=dataset_yaml, epochs=epochs, imgsz=imgsz)
        print("Training completed!")

    def predict(self, img):
        """Predict cards in an image"""
        return self.model.predict(img)

    def save(self, path="best.pt"):
        """Save trained model"""
        self.model.save(path)
