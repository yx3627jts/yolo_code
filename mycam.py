from ultralytics import YOLO

import cv2

model = YOLO(r"yolo11n.pt")
results = model(
    source=0,
    show=True,
    stream=True,
)

for result in results:
    plotted = result.plot()
    cv2.imshow("yolo inference", plotted)
    cv2.waitKey(1)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break