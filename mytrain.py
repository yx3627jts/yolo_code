from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO(r"yolo11n.pt") #加载yolo11n模型
    model.train(                #开启训练
        data='try_broken.yaml', cls=2.0,     #训练数据集为coco8
        epochs=100,              #训练10轮
        imgsz=1280,              #图片尺寸640
        batch=-1,                #训练批次2

        # ========== 数据增强参数 ==========
        hsv_h=0.015,  # 色调变化幅度（默认0.015）
        hsv_s=0.8,  # 饱和度变化（建议加大，模拟不同光照）
        hsv_v=0.5,  # 亮度变化（建议加大，裂纹在不同亮度下差异大）

        degrees=5,  # 旋转角度（±5度，手机拍摄角度通常不大）
        translate=0.1,  # 平移
        scale=0.1,  # 缩放
        shear=0,  # 剪切（建议0，裂纹方向很重要）
        perspective=0,  # 透视变换（建议0）

        flipud=0.0,  # 上下翻转概率（手机通常不会倒着拍，设为0）
        fliplr=0.5,  # 左右翻转概率

        mosaic=0.5,  # Mosaic增强概率（建议降低，对细小裂纹可能拼接后失真）
        mixup=0.0,  # Mixup（建议0，裂纹检测不适合混合两张图）
        copy_paste=0.0,  # Copy-paste（建议0）

        cache="ram",            #缓存否
        workers=2,              #进程
        project="results",
        name="beta4"
        #val=False,              #取消验证
    )