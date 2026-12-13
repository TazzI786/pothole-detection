from ultralytics import YOLO
import os

# Load trained pothole model
model = YOLO("best.pt")

# Input video
video_path = "0504.mp4"

print("Loading model...")
print("Starting video detection...")

results = model.predict(
    source=video_path,
    imgsz=640,
    conf=0.25,
    save=True,
    project="runs/detect",
    name="video_prediction",
    verbose=True
)

print("\nVideo detection completed!")
print("Results saved in:")
print(os.path.abspath("runs/detect/video_prediction"))

#model = YOLO("best.pt")

#results = model.predict(
#    source="test_image.jpg",
#    imgsz=640,
#    conf=0.25,
#    save=True
#)

#print("Detection complete!")