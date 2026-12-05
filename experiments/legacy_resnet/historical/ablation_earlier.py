import os
import cv2
import time
import csv
import gc
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp

# 国内网络加速与离线策略 (防止 HuggingFace 报错)
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
# os.environ['HF_HUB_OFFLINE'] = '1' # 如果之前下载好权重了且不想联网，把这行取消注释

# ==========================================
# 1. 核心参数配置
# ==========================================
class Config:
    # 💡 预实验开关：True=极速测试模式(只用少量数据), False=全量真实训练
    DEBUG_MODE = True  
    DEBUG_SAMPLE_SIZE = 16  # 预实验时，每个数据集只取 16 张图
    
    # 文件夹路径配置 (请确保与您的实际路径严格一致)
    DATA_DIR = './dataset'
    TRAIN_IMG_DIR = os.path.join(DATA_DIR, 'images_train')
    TRAIN_MASK_DIR = os.path.join(DATA_DIR, 'labels_train')
    
    VAL_IMG_DIR = os.path.join(DATA_DIR, 'images_validation')
    VAL_MASK_DIR = os.path.join(DATA_DIR, 'labels_validation')
    
    TEST_IMG_DIR = os.path.join(DATA_DIR, 'images_test')
    TEST_MASK_DIR = os.path.join(DATA_DIR, 'labels_test')
    
    NUM_CLASSES = 3       # 0:背景, 1:类别A(如B线), 2:类别B(如病灶)
    INPUT_SIZE = (512, 512)
    BATCH_SIZE = 8
    EPOCHS = 50           # 每个组合训练的最大轮数
    LR = 1e-4
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    WEIGHT_DIR = "./ablation_weights"
    SCORES_FILE = "ablation_scores_formal.csv"

os.makedirs(Config.WEIGHT_DIR, exist_ok=True)

# ==========================================
# 2. 数据集读取 (支持 Debug 截断)
# ==========================================
class MedicalDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None):
        self.transform = transform
        self.images = []
        self.masks = []
        
        # 遍历图像文件夹
        valid_extensions = ('.jpg', '.jpeg', '.png')
        all_imgs = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(valid_extensions)])
        
        # 💡 如果开启了预实验模式，只取前 N 张图！
        if Config.DEBUG_MODE:
            all_imgs = all_imgs[:Config.DEBUG_SAMPLE_SIZE]
            
        for img_name in all_imgs:
            self.images.append(os.path.join(img_dir, img_name))
            
            # 智能匹配 Mask：假设原图是 .jpg，mask可能是同名的 .png，这里做一个兼容处理
            mask_name_png = os.path.splitext(img_name)[0] + '.png'
            mask_name_jpg = img_name
            
            if os.path.exists(os.path.join(mask_dir, mask_name_png)):
                self.masks.append(os.path.join(mask_dir, mask_name_png))
            else:
                self.masks.append(os.path.join(mask_dir, mask_name_jpg))

    def __len__(self):
        return len(self.images)
    def __getitem__(self, idx):
        # 1. 读原图
        image = cv2.imread(self.images[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 2. 读标签 Mask
        mask = cv2.imread(self.masks[idx], cv2.IMREAD_GRAYSCALE)
        
        # 尺寸对齐保护 (防止极其罕见的标注尺寸错误)
        if image.shape[:2] != mask.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

        # =========================================================
        # 🚨 图像清洗与干扰物抹除 (Zero-padding & Erasing)
        # =========================================================
        
        # (1) 四周涂黑 (保留扇形超声安全区)
        CROP_TOP, CROP_BOTTOM = 55, 540
        CROP_LEFT, CROP_RIGHT = 80, 691
        
        black_image = np.zeros_like(image)
        black_image[CROP_TOP:CROP_BOTTOM, CROP_LEFT:CROP_RIGHT] = image[CROP_TOP:CROP_BOTTOM, CROP_LEFT:CROP_RIGHT]
        image = black_image

        # (2) 抹除左上角固定的 "m" 标识
        # (稍微放宽了一点范围，确保100%覆盖那个m)
        M_TOP, M_BOTTOM = 55, 105
        M_LEFT, M_RIGHT = 265, 335
        image[M_TOP:M_BOTTOM, M_LEFT:M_RIGHT] = 0

        # (3) 动态智能抹除左下角动态文字 (如 "右4")
        TEXT_ROI_TOP, TEXT_ROI_BOTTOM = 450, 540
        TEXT_ROI_LEFT, TEXT_ROI_RIGHT = 80, 250
        
        roi = image[TEXT_ROI_TOP:TEXT_ROI_BOTTOM, TEXT_ROI_LEFT:TEXT_ROI_RIGHT]
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        
        # 二值化提取高亮文字
        _, thresh = cv2.threshold(gray_roi, 180, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w > 5 and h > 5:  # 过滤极小噪点
                pad = 5
                # 计算在原图上的实际坐标，并加上边界保护防止越界
                rect_x1 = max(TEXT_ROI_LEFT + x - pad, 0)
                rect_y1 = max(TEXT_ROI_TOP + y - pad, 0)
                rect_x2 = min(TEXT_ROI_LEFT + x + w + pad, image.shape[1])
                rect_y2 = min(TEXT_ROI_TOP + y + h + pad, image.shape[0])
                
                # 画黑色矩形彻底抹除
                cv2.rectangle(image, (rect_x1, rect_y1), (rect_x2, rect_y2), (0, 0, 0), -1)
        # =========================================================

        # 3. 处理标签类别索引
        mask_multiclass = mask.copy().astype(np.int64)
        mask_multiclass[mask_multiclass > Config.NUM_CLASSES] = 1 

        # 4. 数据增强
        if self.transform:
            augmented = self.transform(image=image, mask=mask_multiclass)
            return augmented['image'], augmented['mask']
            
        return image, mask_multiclass
    

def get_train_transforms():
    return A.Compose([
        A.Resize(Config.INPUT_SIZE[0], Config.INPUT_SIZE[1]),
        A.HorizontalFlip(p=0.5),
        A.ElasticTransform(alpha=1, sigma=50, p=0.3),
        A.GaussNoise(p=0.3),
        A.RandomBrightnessContrast(p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

def get_eval_transforms():
    return A.Compose([
        A.Resize(Config.INPUT_SIZE[0], Config.INPUT_SIZE[1]),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

# ==========================================
# 3. 模型与指标计算
# ==========================================
def build_model(decoder_name, encoder_name, weights="imagenet"):
    kwargs = {"encoder_name": encoder_name, "encoder_weights": weights, "in_channels": 3, "classes": Config.NUM_CLASSES}
    if decoder_name == "Unet": return smp.Unet(**kwargs)
    elif decoder_name == "UnetPlusPlus": return smp.UnetPlusPlus(**kwargs)
    elif decoder_name == "DeepLabV3Plus": return smp.DeepLabV3Plus(**kwargs)
    elif decoder_name == "FPN": return smp.FPN(**kwargs)
    else: raise ValueError("Unknown decoder")

def combined_loss(pred, target):
    return nn.CrossEntropyLoss()(pred, target) + smp.losses.DiceLoss(mode='multiclass')(pred, target)

# 计算批次的 Dice 核心函数 (用于月考验证)
def calc_batch_dice(preds, masks, num_classes):
    dice_scores = []
    for c in range(1, num_classes):
        pred_c = (preds == c)
        target_c = (masks == c)
        intersection = (pred_c & target_c).sum().item()
        union = pred_c.sum().item() + target_c.sum().item()
        if union == 0:
            dice_scores.append(1.0) # 如果都没有预测也没有真值，算100%正确
        else:
            dice_scores.append(2.0 * intersection / union)
    return np.mean(dice_scores)

# ==========================================
# 4. 训练与验证模块 (Train + Val)
# ==========================================
def train_and_validate(decoder_name, encoder_name, weight_save_path):
    print(f"  -> 开始训练 (模式: {'预实验' if Config.DEBUG_MODE else '全量真实'}) ...")
    model = build_model(decoder_name, encoder_name, weights="imagenet").to(Config.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=Config.LR, weight_decay=1e-4)
    
    # 分别加载 Train 和 Validation
    train_set = MedicalDataset(Config.TRAIN_IMG_DIR, Config.TRAIN_MASK_DIR, transform=get_train_transforms())
    val_set = MedicalDataset(Config.VAL_IMG_DIR, Config.VAL_MASK_DIR, transform=get_eval_transforms())
    
    train_loader = DataLoader(train_set, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=4)
    
    best_val_dice = 0.0
    
    for epoch in range(Config.EPOCHS):
        # --- 阶段一：做作业 (Train) ---
        model.train()
        train_loss = 0
        for images, masks in train_loader:
            images, masks = images.to(Config.DEVICE), masks.to(Config.DEVICE).long()
            optimizer.zero_grad()
            loss = combined_loss(model(images), masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        # --- 阶段二：月考 (Validation) ---
        model.eval()
        val_dice_epoch = 0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(Config.DEVICE), masks.to(Config.DEVICE).long()
                preds = torch.argmax(model(images), dim=1)
                val_dice_epoch += calc_batch_dice(preds, masks, Config.NUM_CLASSES)
        
        avg_val_dice = val_dice_epoch / len(val_loader)
        
        # 简单打印一下进度
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"      - Epoch {epoch+1:02d}: Train Loss = {train_loss/len(train_loader):.4f} | Val Dice = {avg_val_dice*100:.2f}%")
        
        # --- 阶段三：保存最聪明的状态 ---
        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            torch.save(model.state_dict(), weight_save_path)
            
    print(f"  -> 训练结束！验证集历史最高 Dice: {best_val_dice*100:.2f}% (模型已保存)")
    
    # 清理内存
    del model, optimizer, train_loader, val_loader
    torch.cuda.empty_cache()
    gc.collect()

# ==========================================
# 5. 高考评估模块 (仅限 Test)
# ==========================================
def evaluate_model(decoder_name, encoder_name, weight_path):
    print(f"  -> 正在进行闭卷高考评估 (Test Set)...")
    model = build_model(decoder_name, encoder_name, weights=None)
    model.load_state_dict(torch.load(weight_path, map_location=Config.DEVICE))
    model = model.to(Config.DEVICE)
    model.eval()

    # 💡 绝对隔离：这里只能读取 Test 文件夹的数据
    test_set = MedicalDataset(Config.TEST_IMG_DIR, Config.TEST_MASK_DIR, transform=get_eval_transforms())
    test_loader = DataLoader(test_set, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=4)

    tp, fp, fn = np.zeros(Config.NUM_CLASSES), np.zeros(Config.NUM_CLASSES), np.zeros(Config.NUM_CLASSES)

    with torch.no_grad():
        for images, masks in test_loader:
            images, masks = images.to(Config.DEVICE), masks.to(Config.DEVICE).long()
            preds = torch.argmax(model(images), dim=1)
            
            for c in range(1, Config.NUM_CLASSES):
                pred_c = (preds == c)
                target_c = (masks == c)
                tp[c] += (pred_c & target_c).sum().item()
                fp[c] += (pred_c & ~target_c).sum().item()
                fn[c] += (~pred_c & target_c).sum().item()

    eps = 1e-7
    iou = tp / (tp + fp + fn + eps)
    dice = (2 * tp) / (2 * tp + fp + fn + eps)
    
    del model, test_loader, test_set
    torch.cuda.empty_cache()
    gc.collect()
    
    return {
        "Class1_IoU": iou[1]*100, "Class1_Dice": dice[1]*100,
        "Class2_IoU": iou[2]*100, "Class2_Dice": dice[2]*100,
        "Mean_IoU": np.mean(iou[1:])*100, "Mean_Dice": np.mean(dice[1:])*100
    }

# ==========================================
# 6. 主调度系统
# ==========================================
def main():
    decoders = ["Unet", "UnetPlusPlus", "DeepLabV3Plus", "FPN"]
    encoders = ["resnet34", "efficientnet-b3", "mobilenet_v2", "mit_b2"]
    
    total_experiments = len(decoders) * len(encoders)
    current_exp = 1
    
    print("="*60)
    print(f"🚀 开始权威消融实验 | 总计 {total_experiments} 个模型组合")
    if Config.DEBUG_MODE:
        print("⚠️  当前处于【预实验 (DEBUG) 模式】，数据已被截断，速度极快！")
    else:
        print("🔥  当前处于【全量真实训练模式】，请保证散热良好！")
    print("="*60)
    
    file_exists = os.path.isfile(Config.SCORES_FILE)
    with open(Config.SCORES_FILE, mode='a', newline='') as csv_file:
        fieldnames = ['Decoder', 'Encoder', 'Class1_IoU(%)', 'Class1_Dice(%)', 'Class2_IoU(%)', 'Class2_Dice(%)', 'Mean_IoU(%)', 'Mean_Dice(%)']
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        for decoder in decoders:
            for encoder in encoders:
                print(f"\n[{current_exp}/{total_experiments}] 组合: {decoder} + {encoder}")
                
                weight_path = os.path.join(Config.WEIGHT_DIR, f"{decoder}_{encoder}_best.pth")
                
                # 🚀 健壮性升级：使用 try...except 包裹模型训练和评估
                try:
                    # 💡 提前排雷：尝试构建一下空模型，如果不兼容会立刻在此处抛出报错，跳入 except
                    _ = build_model(decoder, encoder, weights=None)
                    del _ # 删除测试模型，释放内存
                    
                    if os.path.exists(weight_path):
                        print(f"  -> ⚡ 发现已训练的 {decoder}+{encoder} 最佳权重，跳过训练！")
                    else:
                        start_t = time.time()
                        train_and_validate(decoder, encoder, weight_path)
                        print(f"  -> 耗时: {(time.time()-start_t)/60:.1f} 分钟。")
                    
                    # 评估模型
                    metrics = evaluate_model(decoder, encoder, weight_path)
                    print(f"  -> ⭐ 高考成绩: Mean_Dice = {metrics['Mean_Dice']:.2f}% | Mean_IoU = {metrics['Mean_IoU']:.2f}%")
                    
                    # 正常写入成绩
                    writer.writerow({
                        'Decoder': decoder, 'Encoder': encoder,
                        'Class1_IoU(%)': f"{metrics['Class1_IoU']:.2f}", 'Class1_Dice(%)': f"{metrics['Class1_Dice']:.2f}",
                        'Class2_IoU(%)': f"{metrics['Class2_IoU']:.2f}", 'Class2_Dice(%)': f"{metrics['Class2_Dice']:.2f}",
                        'Mean_IoU(%)': f"{metrics['Mean_IoU']:.2f}", 'Mean_Dice(%)': f"{metrics['Mean_Dice']:.2f}"
                    })

                except Exception as e:
                    # 🚨 捕获到不兼容或其他致命错误
                    print(f"  -> ❌ 失败! 模型组合不兼容或出错: {e}")
                    print(f"  -> ⏩ 已自动跳过并标记该组合...")
                    
                    # 在 CSV 中优雅地记录 N/A，保持表格对齐
                    writer.writerow({
                        'Decoder': decoder, 'Encoder': encoder,
                        'Class1_IoU(%)': "N/A", 'Class1_Dice(%)': "N/A",
                        'Class2_IoU(%)': "N/A", 'Class2_Dice(%)': "N/A",
                        'Mean_IoU(%)': "N/A", 'Mean_Dice(%)': "N/A"
                    })
                
                # 清理显存并准备下一个组合
                torch.cuda.empty_cache()
                csv_file.flush()
                current_exp += 1

    print("\n" + "="*60)
    print(f"🎉 全部实验圆满完成！最终公平裁决的分数已保存至: {Config.SCORES_FILE}")
    print("="*60)

if __name__ == '__main__':
    main()