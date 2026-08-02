from ultralytics import YOLO

model = YOLO(r"C:\code\deepleaning\ultralytics-8.3.163\results\beta01\weights\best.pt")
model.predict(
    source=r"C:\code\deepleaning\make_datasets\good_phoneImgs\train\images",
    save=True,
    show=False,
    # save_txt=True,

)