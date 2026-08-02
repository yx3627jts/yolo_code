from ultralytics import YOLO
import os
from pathlib import Path
from collections import Counter
from PIL import Image, ImageEnhance
import random


def check_data_distribution(data_path):
    """检查数据集分布，提示类别不平衡问题"""
    print("=" * 50)
    print("数据集分布检查")
    print("=" * 50)

    for split in ['train', 'val']:
        split_dir = Path(data_path) / split
        if not split_dir.exists():
            continue

        class_counts = {}
        for cls_dir in sorted(split_dir.iterdir()):
            if cls_dir.is_dir():
                count = len(list(cls_dir.glob('*')))
                class_counts[cls_dir.name] = count

        total = sum(class_counts.values())
        print(f"\n【{split}集】总计: {total} 张")
        for cls_name, count in sorted(class_counts.items()):
            ratio = count / total * 100
            print(f"  • {cls_name}: {count} 张 ({ratio:.1f}%)")

        # 检查不平衡
        if len(class_counts) >= 2:
            max_c = max(class_counts.values())
            min_c = min(class_counts.values())
            if max_c / min_c > 1.5:
                print(f"  ⚠️  类别不平衡比例: {max_c / min_c:.1f}:1，建议扩充少数类样本")
    print()


def quick_balance(data_path, target_ratio=0.9):
    """
    对训练集少数类做快速离线增强（仅翻转+亮度微调）
    注意：这会在原目录生成增强图片，建议先备份
    """
    train_dir = Path(data_path) / 'train'
    if not train_dir.exists():
        return

    class_counts = {cls_dir.name: len(list(cls_dir.glob('*')))
                    for cls_dir in train_dir.iterdir() if cls_dir.is_dir()}

    if len(class_counts) < 2:
        return

    max_count = max(class_counts.values())
    aug_count = 0

    for cls_name, count in class_counts.items():
        if count < max_count * target_ratio:
            cls_dir = train_dir / cls_name
            images = list(cls_dir.glob('*'))
            needed = int(max_count * target_ratio) - count

            idx = 0
            while needed > 0:
                src = images[idx % len(images)]
                dst = cls_dir / f"{src.stem}_bal{idx}{src.suffix}"
                if dst.exists():
                    idx += 1
                    continue

                img = Image.open(src).convert('RGB')
                # 保守增强：仅水平翻转 + 轻微亮度变化
                if random.random() > 0.5:
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
                enhancer = ImageEnhance.Brightness(img)
                img = enhancer.enhance(random.uniform(0.85, 1.15))
                img.save(dst)

                needed -= 1
                idx += 1
                aug_count += 1

    if aug_count > 0:
        print(f"✅ 已自动生成 {aug_count} 张增强图片平衡训练集\n")


if __name__ == '__main__':
    # ==========================================
    # 路径配置
    # ==========================================
    DATA_PATH = r'C:\code\deepleaning\ultralytics-8.3.163\datasets\cls_brokenPhone'
    PROJECT = 'results'
    NAME = 'beta_improved'

    # 如果需要自动平衡数据，取消下面这行注释（首次运行建议开启）
    # quick_balance(DATA_PATH, target_ratio=0.9)

    check_data_distribution(DATA_PATH)

    # ==========================================
    # 阶段1：冻结Backbone，训练分类头（15轮）
    # ==========================================
    print("=" * 50)
    print("阶段1：冻结Backbone，训练分类头")
    print("原理：保护预训练特征，让分类头快速收敛到合理初值")
    print("=" * 50)

    model = YOLO('yolo11n-cls.pt')

    model.train(
        data=DATA_PATH,
        epochs=15,
        patience=10,
        imgsz=224,
        batch=32,
        device=0,

        # 学习率：阶段1用中等学习率快速收敛
        lr0=0.001,
        lrf=0.0001,
        cos_lr=True,  # ⭐ 余弦退火，避免学习率断崖式下降
        warmup_epochs=3,  # ⭐ 预热3轮，防止初期梯度爆炸

        optimizer='AdamW',
        dropout=0.3,  # 较高dropout，防止head过拟合
        weight_decay=0.001,
        label_smoothing=0.1,  # ⭐ 标签平滑，缓解类别不平衡导致的过拟合

        # 保守增强（您的策略完全正确，保持不变）
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.01,
        hsv_s=0.3,
        hsv_v=0.2,
        scale=0.1,
        translate=0.05,

        freeze=20,  # ⭐ 冻结前20层（backbone），只训练head

        workers=0,
        seed=42,
        cache=False,
        amp=True,  # ⭐ 混合精度，加速+省显存
        plots=True,
        save=True,
        save_period=5,
        project=PROJECT,
        name=f'{NAME}_phase1',
        exist_ok=True
    )

    # ==========================================
    # 阶段2：解冻微调（35轮）
    # ==========================================
    print("\n" + "=" * 50)
    print("阶段2：解冻全部层，端到端微调")
    print("原理：在head已收敛的基础上，用小学习率微调特征提取")
    print("=" * 50)

    phase1_best = Path(PROJECT) / f'{NAME}_phase1' / 'weights' / 'best.pt'
    model = YOLO(str(phase1_best))

    model.train(
        data=DATA_PATH,
        epochs=35,  # 总计50轮
        patience=15,
        imgsz=224,
        batch=32,
        device=0,

        # 学习率：降低10倍，防止破坏预训练特征
        lr0=0.0001,
        lrf=0.00001,
        cos_lr=True,
        warmup_epochs=1,  # 微调阶段只需1轮预热

        optimizer='AdamW',
        dropout=0.15,  # 降低dropout，让模型充分拟合细节
        weight_decay=0.001,
        label_smoothing=0.05,  # 降低标签平滑

        # 微调阶段：略微开放增强，模拟真实拍摄差异
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        degrees=5.0,  # ⭐ 轻微旋转（±5°），模拟拍摄角度偏差
        shear=2.0,  # ⭐ 轻微剪切
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        hsv_h=0.01,
        hsv_s=0.3,
        hsv_v=0.2,
        scale=0.15,  # 略微增大缩放
        translate=0.05,

        freeze=0,  # ⭐ 解冻全部层

        workers=0,
        seed=42,
        cache=False,
        amp=True,
        plots=True,
        save=True,
        save_period=5,
        project=PROJECT,
        name=f'{NAME}_phase2',
        exist_ok=True
    )

    # ==========================================
    # 最终评估与诊断
    # ==========================================
    print("\n" + "=" * 50)
    print("最终评估")
    print("=" * 50)

    final_best = Path(PROJECT) / f'{NAME}_phase2' / 'weights' / 'best.pt'
    model = YOLO(str(final_best))

    # 在验证集上评估
    metrics = model.val(data=DATA_PATH, split='val')
    print(f"\n📊 验证集 Top-1 Accuracy: {metrics.top1:.4f}")
    print(f"📊 验证集 Top-5 Accuracy: {metrics.top5:.4f}")

    # 如果有test集，也评估一下
    test_dir = Path(DATA_PATH) / 'test'
    if test_dir.exists():
        print("\n" + "-" * 50)
        test_metrics = model.val(data=DATA_PATH, split='test')
        print(f"📊 测试集 Top-1 Accuracy: {test_metrics.top1:.4f}")

    print("\n" + "=" * 50)
    print("✅ 训练完成！")
    print(f"最佳模型路径: {final_best}")
    print("=" * 50)
    print("\n关键改进说明：")
    print("1. 【两阶段训练】先冻 backbone 训练 head，再解冻微调，避免破坏预训练权重")
    print("2. 【余弦退火+预热】学习率平滑变化，消除 val/loss 的剧烈震荡")
    print("3. 【标签平滑】缓解类别不平衡（crack 样本多）导致的过拟合")
    print("4. 【混合精度】AMP 加速训练，节省显存")
    print("5. 【阶段2增强】轻微旋转/剪切，提升对拍摄角度变化的鲁棒性")
    print("6. 【数据平衡】可选的 quick_balance() 自动扩充 no_crack 样本")
    print("=" * 50)