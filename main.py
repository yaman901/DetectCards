import os
from src.model import CardDetector
from src.utils import parse_card_name

# Create detector
detector = CardDetector("runs/detect/train3/weights/best.pt")
results = detector.predict("data/test.jpg")

for box in results[0].boxes:
    cls_id = int(box.cls[0])
    card_name = detector.model.names[cls_id]
    suit, value = parse_card_name(card_name)
    print(f"suit={suit}, value={value}")