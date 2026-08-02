from ultralytics import YOLO
import shutil
from pathlib import Path

# ==================== 配置 ====================
MODEL_PATH = r'C:\code\deepleaning\ultralytics-8.3.163\results\beta01\weights\best.pt'
VAL_DIR = r'C:\code\deepleaning\ultralytics-8.3.163\datasets\cls_brokenPhone\val'
OUTPUT_DIR = r'C:\code\deepleaning\make_datasets\debug_wrong'
# ==================== ====================

model = YOLO(MODEL_PATH)
output_dir = Path(OUTPUT_DIR)
output_dir.mkdir(parents=True, exist_ok=True)

# 创建两个文件夹放错题
fp_dir = output_dir / 'false_positive_完好被误判为碎屏'
fn_dir = output_dir / 'false_negative_碎屏被误判为完好'
fp_dir.mkdir(exist_ok=True)
fn_dir.mkdir(exist_ok=True)

print("开始分析验证集错题...\n")

for cls_folder in ['crack', 'no_crack']:
    true_cls = cls_folder
    folder_path = Path(VAL_DIR) / cls_folder

    for img_path in folder_path.glob('*'):
        if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
            continue

        # 预测
        results = model(str(img_path), verbose=False)
        pred_cls = results[0].names[int(results[0].probs.top1)]
        conf = float(results[0].probs.top1conf)

        # 判错了
        if pred_cls != true_cls:
            if true_cls == 'no_crack' and pred_cls == 'crack':
                # 完好手机被当成碎屏（这是当前最严重的问题）
                dst = fp_dir / f"{conf:.2f}_{img_path.name}"
                shutil.copy(str(img_path), str(dst))
                print(f"❌ FP: {img_path.name} -> 判为 crack (置信度 {conf:.3f})")
            else:
                dst = fn_dir / f"{conf:.2f}_{img_path.name}"
                shutil.copy(str(img_path), str(dst))
                print(f"❌ FN: {img_path.name} -> 判为 no_crack (置信度 {conf:.3f})")

print(f"\n✅ 完成！错题已保存到: {OUTPUT_DIR}")
print(f"   • {fp_dir} : 完好手机被误判为碎屏（重点看！）")
print(f"   • {fn_dir} : 碎屏被误判为完好")