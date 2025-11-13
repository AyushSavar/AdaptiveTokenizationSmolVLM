import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import AutoProcessor, AutoModelForVision2Seq
from PIL import Image
import numpy as np
import cv2
from pycocotools.coco import COCO
from tqdm import tqdm
import json
import os
from typing import Dict, Tuple, List
from dataclasses import dataclass


@dataclass
class ComplexityConfig:
    w_edge: float = 0.5
    w_texture: float = 0.3
    w_semantic: float = 0.2
    min_tokens: int = 256
    max_tokens: int = 1024
    alpha: float = 800
    beta: float = 200


class SemanticRichnessEstimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class ComplexityEstimator:
    def __init__(self, config: ComplexityConfig, device='cuda'):
        self.config = config
        self.device = device
        self.semantic_estimator = SemanticRichnessEstimator().to(device)
        self.semantic_estimator.eval()
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def compute_edge_density(self, image: np.ndarray) -> float:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        edge_density = np.mean(magnitude) / 255.0
        return float(edge_density)
    
    def compute_texture_variance(self, image: np.ndarray) -> float:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        kernel_size = 7
        gray_float = gray.astype(np.float32)
        
        mean = cv2.blur(gray_float, (kernel_size, kernel_size))
        mean_sq = cv2.blur(gray_float**2, (kernel_size, kernel_size))
        
        variance = mean_sq - mean**2
        
        texture_variance = np.mean(variance) / (255.0**2)
        return float(texture_variance)
    
    def compute_semantic_richness(self, image: Image.Image) -> float:
        with torch.no_grad():
            img_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
            semantic_score = self.semantic_estimator(img_tensor)
            return float(semantic_score.item())
    
    def compute_complexity_score(self, image: Image.Image) -> Dict[str, float]:
        img_np = np.array(image)
        
        edge_density = self.compute_edge_density(img_np)
        texture_variance = self.compute_texture_variance(img_np)
        semantic_richness = self.compute_semantic_richness(image)
        
        complexity_score = (
            self.config.w_edge * edge_density +
            self.config.w_texture * texture_variance +
            self.config.w_semantic * semantic_richness
        )
        
        return {
            'edge_density': edge_density,
            'texture_variance': texture_variance,
            'semantic_richness': semantic_richness,
            'complexity_score': complexity_score
        }
    
    def compute_token_budget(self, complexity_score: float) -> int:
        token_budget = int(self.config.alpha * complexity_score + self.config.beta)
        token_budget = max(self.config.min_tokens, 
                          min(self.config.max_tokens, token_budget))
        return token_budget


class AdaptiveSmolVLMProcessor:
    def __init__(self, model_name: str, config: ComplexityConfig, device='cuda'):
        self.base_processor = AutoProcessor.from_pretrained(model_name)
        self.complexity_estimator = ComplexityEstimator(config, device)
        self.config = config
        self.device = device
    
    def process_image_adaptive(self, image: Image.Image) -> Tuple[torch.Tensor, Dict]:
        complexity_info = self.complexity_estimator.compute_complexity_score(image)
        token_budget = self.complexity_estimator.compute_token_budget(
            complexity_info['complexity_score']
        )
        
        H, W = image.size[1], image.size[0]
        patch_size = 16
        downsample_factor = np.sqrt((H * W) / (token_budget * patch_size**2))
        downsample_factor = max(1.0, downsample_factor)
        
        new_H = int(H / downsample_factor)
        new_W = int(W / downsample_factor)
        
        new_H = (new_H // patch_size) * patch_size
        new_W = (new_W // patch_size) * patch_size
        
        resized_image = image.resize((new_W, new_H), Image.BILINEAR)
        
        complexity_info['token_budget'] = token_budget
        complexity_info['downsample_factor'] = downsample_factor
        complexity_info['original_size'] = (W, H)
        complexity_info['resized_size'] = (new_W, new_H)
        
        return resized_image, complexity_info
    
    def __call__(self, images, text=None, **kwargs):

        if isinstance(images, list):
            processed_images = []
            complexity_infos = []
            for img in images:
                proc_img, comp_info = self.process_image_adaptive(img)
                processed_images.append(proc_img)
                complexity_infos.append(comp_info)
        else:
            processed_images, complexity_infos = self.process_image_adaptive(images)
            complexity_infos = [complexity_infos]
        
        outputs = self.base_processor(
            images=processed_images,
            text=text,
            return_tensors="pt",
            **kwargs
        )
        
        outputs['complexity_info'] = complexity_infos
        return outputs


class COCOCaptionDataset(Dataset):

    def __init__(self, coco_root: str, ann_file: str, processor, max_samples=None):
        self.coco_root = coco_root
        self.coco = COCO(ann_file)
        self.processor = processor
        
        self.img_ids = list(self.coco.imgs.keys())
        if max_samples:
            self.img_ids = self.img_ids[:max_samples]
    
    def __len__(self):
        return len(self.img_ids)
    
    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_info = self.coco.imgs[img_id]
        
        img_path = os.path.join(self.coco_root, img_info['file_name'])
        image = Image.open(img_path).convert('RGB')
        
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        captions = [ann['caption'] for ann in anns]
        
        return {
            'image': image,
            'captions': captions,
            'image_id': img_id
        }


class AdaptiveSmolVLMTrainer:

    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolVLM-Instruct",
        complexity_config: ComplexityConfig = None,
        device: str = 'cuda'
    ):
        self.device = device
        self.config = complexity_config or ComplexityConfig()
        
        print(f"Loading model: {model_name}")
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if 'cuda' in device else torch.float32,
            device_map=device
        )
        
        self.processor = AdaptiveSmolVLMProcessor(
            model_name, 
            self.config, 
            device
        )
        
        self.model.eval()
    
    def generate_caption(self, image: Image.Image, max_tokens: int = 64) -> Tuple[str, Dict]:

        prompt = "Describe this image."
        inputs = self.processor(
            images=image,
            text=prompt,
            return_tensors="pt"
        ).to(self.device)
        
        complexity_info = inputs.pop('complexity_info')[0]
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False
            )
        
        caption = self.processor.base_processor.decode(
            outputs[0], 
            skip_special_tokens=True
        )
        
        if prompt in caption:
            caption = caption.replace(prompt, '').strip()
        
        return caption, complexity_info
    
    def evaluate_on_coco(
        self,
        coco_root: str,
        ann_file: str,
        num_samples: int = 1500,
        batch_size: int = 1,
        output_file: str = 'predictions.json'
    ):

        print(f"Evaluating on {num_samples} samples from COCO...")
        
        dataset = COCOCaptionDataset(
            coco_root=coco_root,
            ann_file=ann_file,
            processor=self.processor,
            max_samples=num_samples
        )
        
        predictions = []
        complexity_stats = []
        
        for i in tqdm(range(len(dataset)), desc="Generating captions"):
            sample = dataset[i]
            image = sample['image']
            image_id = sample['image_id']
            
            caption, complexity_info = self.generate_caption(image)
            
            predictions.append({
                'image_id': image_id,
                'caption': caption
            })
            
            complexity_stats.append(complexity_info)
        
        with open(output_file, 'w') as f:
            json.dump(predictions, f)
        
        avg_tokens = np.mean([info['token_budget'] for info in complexity_stats])
        avg_downsample = np.mean([info['downsample_factor'] for info in complexity_stats])
        avg_complexity = np.mean([info['complexity_score'] for info in complexity_stats])
        
        print(f"\n=== Statistics ===")
        print(f"Average tokens per image: {avg_tokens:.1f}")
        print(f"Average downsample factor: {avg_downsample:.2f}")
        print(f"Average complexity score: {avg_complexity:.3f}")
        print(f"Predictions saved to: {output_file}")
        
        return predictions, complexity_stats


def train_semantic_estimator(
    coco_root: str,
    ann_file: str,
    num_epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    device: str = 'cuda',
    use_yolo: bool = True,
    yolo_model: str = 'yolov8n.pt'
):

    print("Training Semantic Richness Estimator...")
    
    model = SemanticRichnessEstimator().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    
    coco = COCO(ann_file)
    img_ids = list(coco.imgs.keys())
    
    yolo_detector = None
    if use_yolo:
        try:
            from ultralytics import YOLO
            print(f"Loading YOLO model ({yolo_model}) for pseudo-label generation...")
            yolo_detector = YOLO(yolo_model)
            print("✓ YOLO loaded successfully")
        except ImportError:
            print("Warning: ultralytics not installed. Install with: pip install ultralytics")
            print("Falling back to COCO ground-truth annotations for pseudo-labels")
            use_yolo = False
    
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        
        np.random.shuffle(img_ids)
        
        for i in tqdm(range(0, len(img_ids), batch_size), desc=f"Epoch {epoch+1}/{num_epochs}"):
            batch_ids = img_ids[i:i+batch_size]
            
            images = []
            labels = []
            
            for img_id in batch_ids:
                try:
                    img_info = coco.imgs[img_id]
                    img_path = os.path.join(coco_root, img_info['file_name'])
                    image = Image.open(img_path).convert('RGB')
                    
                    if use_yolo and yolo_detector is not None:
                        results = yolo_detector(image, verbose=False)
                        num_objects = len(results[0].boxes) if len(results) > 0 else 0
                    else:
                        ann_ids = coco.getAnnIds(imgIds=img_id)
                        num_objects = len(ann_ids)
                    
                    label = min(num_objects / 20.0, 1.0)
                    
                    images.append(preprocess(image))
                    labels.append(label)
                except:
                    continue
            
            if len(images) == 0:
                continue
            
            images = torch.stack(images).to(device)
            labels = torch.tensor(labels, dtype=torch.float32).to(device).unsqueeze(1)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / (len(img_ids) / batch_size)
        print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")
    
    torch.save(model.state_dict(), 'semantic_estimator.pth')
    print("Semantic estimator saved to: semantic_estimator.pth")
    
    return model


def compare_baseline_vs_adaptive(
    coco_root: str,
    ann_file: str,
    num_samples: int = 100
):
 
    print("Comparing Baseline vs Adaptive Tokenization...")
    
    baseline_config = ComplexityConfig(
        min_tokens=1024,
        max_tokens=1024,
        alpha=0,
        beta=1024
    )
    baseline_trainer = AdaptiveSmolVLMTrainer(complexity_config=baseline_config)
    
    adaptive_config = ComplexityConfig()
    adaptive_trainer = AdaptiveSmolVLMTrainer(complexity_config=adaptive_config)
    
    print("\n=== Evaluating Baseline ===")
    baseline_preds, baseline_stats = baseline_trainer.evaluate_on_coco(
        coco_root=coco_root,
        ann_file=ann_file,
        num_samples=num_samples,
        output_file='baseline_predictions.json'
    )
    
    print("\n=== Evaluating Adaptive ===")
    adaptive_preds, adaptive_stats = adaptive_trainer.evaluate_on_coco(
        coco_root=coco_root,
        ann_file=ann_file,
        num_samples=num_samples,
        output_file='adaptive_predictions.json'
    )
    
    return baseline_preds, adaptive_preds, baseline_stats, adaptive_stats


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Adaptive SmolVLM on COCO')
    parser.add_argument('--coco_root', type=str, required=True,
                       help='Path to COCO images directory')
    parser.add_argument('--ann_file', type=str, required=True,
                       help='Path to COCO annotations file')
    parser.add_argument('--mode', type=str, default='evaluate',
                       choices=['train_semantic', 'evaluate', 'compare'],
                       help='Mode: train_semantic, evaluate, or compare')
    parser.add_argument('--num_samples', type=int, default=1500,
                       help='Number of samples to evaluate')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda or cpu)')
    
    args = parser.parse_args()
    
    if args.mode == 'train_semantic':
        train_semantic_estimator(
            coco_root=args.coco_root,
            ann_file=args.ann_file,
            device=args.device
        )
    
    elif args.mode == 'evaluate':
        trainer = AdaptiveSmolVLMTrainer(device=args.device)
        trainer.evaluate_on_coco(
            coco_root=args.coco_root,
            ann_file=args.ann_file,
            num_samples=args.num_samples
        )
    
    elif args.mode == 'compare':
        compare_baseline_vs_adaptive(
            coco_root=args.coco_root,
            ann_file=args.ann_file,
            num_samples=args.num_samples
        )
