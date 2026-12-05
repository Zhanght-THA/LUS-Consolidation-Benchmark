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
import segmentation_models_pytorch as smpdda
from tqdm import tqdm
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_OFFLINE'] = '1'
# ==========================================
# Config Configuration
# ==========================================
class Config:
    DIA_IMG_DIR = './data/dia/images'
    DIA_MASK_DIR = './data/dia/masks'
    DE_IMG_DIR = './data/dedataset/images'
    DE_MASK_DIR = './data/dedataset/masks'
    
    NUM_CLASSES = 3
    INPUT_SIZE = (512, 512)
    BATCH_SIZE = 8
    EPOCHS = 50   # 每个组合训练的轮数
    LR = 1e-4
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
 
    WEIGHT_DIR = "./ablation_weights"

    SCORES_FILE = "ablation_scores.csv"

os.makedirs(Config.WEIGHT_DIR, exist_ok=True)

class UltrasoundDataset(Dataset):
    def __init__(self, img_dirs, mask_dirs, class_indices, transform=None):
        self.transform = transform
        self.images, self.masks, self.class_indices, self.is_de_dataset = [], [], [], []
        for img_dir, mask_dir, cls_idx in zip(img_dirs, mask_dirs, class_indices):
            is_de = 'dedataset' in img_dir
            for img_name in os.listdir(img_dir):
                if img_name.endswith('.jpg') or img_name.endswith('.png'):
                    self.images.append(os.path.join(img_dir, img_name))
                    self.masks.append(os.path.join(mask_dir, img_name))
                    self.class_indices.append(cls_idx)
                    self.is_de_dataset.append(is_de)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = cv2.imread(self.images[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.masks[idx], cv2.IMREAD_GRAYSCALE)
        
        if self.is_de_dataset[idx]:
            h, w = image.shape[:2]
            crop_h = int(h * 0.6)
            image = image[:crop_h, :, :]
            mask = mask[:crop_h, :]

        mask_multiclass = np.zeros_like(mask, dtype=np.int64)
        mask_multiclass[mask > 127] = self.class_indices[idx]

        if self.transform:
            augmented = self.transform(image=image, mask=mask_multiclass)
            return augmented['image'], augmented['mask']
        return image, mask_multiclass

def get_train_transforms():
    return A.Compose([
        A.Resize(Config.INPUT_SIZE[0], Config.INPUT_SIZE[1]),
        A.HorizontalFlip(p=0.5),
        A.ElasticTransform(alpha=1, sigma=50, p=0.3),
        A.GaussNoise( p=0.3),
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


def build_model(decoder_name, encoder_name,weights="imagenet"):
    kwargs = {
        "encoder_name": encoder_name,
        "encoder_weights": weights,
        "in_channels": 3,
        "classes": Config.NUM_CLASSES
    }
    if decoder_name == "Unet":
        return smp.Unet(**kwargs)
    elif decoder_name == "UnetPlusPlus":
        return smp.UnetPlusPlus(**kwargs)
    elif decoder_name == "DeepLabV3Plus":
        return smp.DeepLabV3Plus(**kwargs)
    elif decoder_name == "FPN":
        return smp.FPN(**kwargs)
    else:
        raise ValueError(f"Unknown decoder: {decoder_name}")

def combined_loss(pred, target):
    return nn.CrossEntropyLoss()(pred, target) + smp.losses.DiceLoss(mode='multiclass')(pred, target)


def train_model(decoder_name, encoder_name, weight_save_path):
    print(f"  -> 开始训练...")
    model = build_model(decoder_name, encoder_name,weights="imagenet").to(Config.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=Config.LR, weight_decay=1e-4)
    
    dataset = UltrasoundDataset([Config.DIA_IMG_DIR, Config.DE_IMG_DIR], 
                                [Config.DIA_MASK_DIR, Config.DE_MASK_DIR], 
                                [1, 2], transform=get_train_transforms())
    dataloader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=4)
    
    for epoch in range(Config.EPOCHS):
        model.train()
        for images, masks in dataloader:
            images, masks = images.to(Config.DEVICE), masks.to(Config.DEVICE).long()
            optimizer.zero_grad()
            loss = combined_loss(model(images), masks)
            loss.backward()
            optimizer.step()
        print(f"    - 已完成 Epoch {epoch+1}/{Config.EPOCHS} | Loss: {loss.item():.4f}")

    torch.save(model.state_dict(), weight_save_path)
    

    del model, optimizer, dataloader, dataset
    torch.cuda.empty_cache()
    gc.collect()


def evaluate_model(decoder_name, encoder_name, weight_path):
    print(f"  -> 正在评估...")
    model = build_model(decoder_name, encoder_name,weights=None)
    model.load_state_dict(torch.load(weight_path, map_location=Config.DEVICE))
    model = model.to(Config.DEVICE)
    model.eval()

    dataset = UltrasoundDataset([Config.DIA_IMG_DIR, Config.DE_IMG_DIR], 
                                [Config.DIA_MASK_DIR, Config.DE_MASK_DIR], 
                                [1, 2], transform=get_eval_transforms())
    dataloader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=4)

    tp, fp, fn = np.zeros(Config.NUM_CLASSES), np.zeros(Config.NUM_CLASSES), np.zeros(Config.NUM_CLASSES)

    with torch.no_grad():
        for images, masks in dataloader:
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
    
    del model, dataloader, dataset
    torch.cuda.empty_cache()
    gc.collect()
    
    return {
        "DIA_IoU": iou[1]*100, "DIA_Dice": dice[1]*100,
        "DE_IoU": iou[2]*100,  "DE_Dice": dice[2]*100,
        "Mean_IoU": np.mean(iou[1:])*100, "Mean_Dice": np.mean(dice[1:])*100
    }

def main():
    decoders = ["Unet", "UnetPlusPlus", "DeepLabV3Plus", "FPN"]
    encoders = ["resnet34", "efficientnet-b3", "mobilenet_v2", "mit_b2"]
    
    total_experiments = len(decoders) * len(encoders)
    current_exp = 1
    
    print("="*60)
    print(f"🚀 开始自动化消融实验 | 总计 {total_experiments} 个模型组合")
    print("="*60)
    
    completed_combinations = set()
    file_exists = os.path.isfile(Config.SCORES_FILE)
    if file_exists:
        with open(Config.SCORES_FILE, mode='r') as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:

                completed_combinations.add((row['Decoder'], row['Encoder']))

    with open(Config.SCORES_FILE, mode='a', newline='') as csv_file:
        fieldnames = ['Decoder', 'Encoder', 'DIA_IoU(%)', 'DIA_Dice(%)', 'DE_IoU(%)', 'DE_Dice(%)', 'Mean_IoU(%)', 'Mean_Dice(%)']
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        for decoder in decoders:
            for encoder in encoders:

                if (decoder, encoder) in completed_combinations:
                    print(f"\n[{current_exp}/{total_experiments}] ⏭️ 测试组合: {decoder} + {encoder} [已出成绩，完美跳过]")
                    current_exp += 1
                    continue
                
                print(f"\n[{current_exp}/{total_experiments}] 正在测试组合: {decoder} + {encoder}")
                
                weight_filename = f"{decoder}_{encoder}_epoch_50.pth"
                weight_path = os.path.join(Config.WEIGHT_DIR, weight_filename)
                

                if os.path.exists(weight_path):
                    print(f"  -> ⚡ 发现已训练的权重，跳过训练，直接补测评估！")
                else:
                    start_t = time.time()
                    train_model(decoder, encoder, weight_path)
                    print(f"  -> 训练完成，耗时: {(time.time()-start_t)/60:.1f} 分钟。已保存至 {weight_path}")
                

                metrics = evaluate_model(decoder, encoder, weight_path)
                print(f"  -> ⭐ 评估结果: Mean_Dice = {metrics['Mean_Dice']:.2f}% | Mean_IoU = {metrics['Mean_IoU']:.2f}%")
                
                writer.writerow({
                    'Decoder': decoder,
                    'Encoder': encoder,
                    'DIA_IoU(%)': f"{metrics['DIA_IoU']:.2f}",
                    'DIA_Dice(%)': f"{metrics['DIA_Dice']:.2f}",
                    'DE_IoU(%)': f"{metrics['DE_IoU']:.2f}",
                    'DE_Dice(%)': f"{metrics['DE_Dice']:.2f}",
                    'Mean_IoU(%)': f"{metrics['Mean_IoU']:.2f}",
                    'Mean_Dice(%)': f"{metrics['Mean_Dice']:.2f}"
                })
                csv_file.flush()
                completed_combinations.add((decoder, encoder)) 
                current_exp += 1

    print("\n" + "="*60)
    print(f"🎉 全部 16 组消融实验执行完毕！")
    print(f"📊 成绩单已保存至: {Config.SCORES_FILE}")
    print(f"💾 模型权重已保存在: {Config.WEIGHT_DIR} 文件夹中")
    print("="*60)
if __name__ == '__main__':
    main()