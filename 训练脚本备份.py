from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO(r"yolo11n.pt") #加载yolo11n模型
    model.train(                #开启训练
        data=r"coco128.yaml",     #训练数据集为coco8
        epochs=10,              #训练10轮
        imgsz=640,              #图片尺寸640
        batch=-1,                #训练批次2
        cache="ram",            #缓存否
        workers=1,              #进程
    )