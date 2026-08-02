from ultralytics import YOLO

model = YOLO(r"yolo11n-seg.pt")
print(model.task)