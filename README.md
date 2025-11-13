# Adaptive Tokenization Strategy (ATS) for SmolVLM

## Project Description
This project implements a content-aware adaptive visual tokenization method for SmolVLM. It dynamically adjusts the number of visual tokens based on image complexity to reduce computation while maintaining caption quality.

---

## Proposed Model Diagram

![Adaptive Tokenization Diagram](ats_diagram_boxes.jpg)

---

## Instructions to Run (Start to End)

### 1. Install Dependencies
```bash
pip install torch torchvision transformers pillow numpy opencv-python pycocotools ultralytics matplotlib seaborn
```

### 2. Prepare COCO Dataset
Download MS COCO 2017 and arrange as:
```
coco/
    train2017/
    val2017/
    annotations/
        captions_train2017.json
        captions_val2017.json
```

### 3. Train Semantic Richness Estimator
```bash
python adaptive_smolvlm.py     --mode train_semantic     --coco_root path/to/coco/train2017     --ann_file path/to/annotations/captions_train2017.json     --device cuda
```
Produces:
- semantic_estimator.pth

### 4. Run Caption Generation (Adaptive Mode)
```bash
python adaptive_smolvlm.py     --mode evaluate     --coco_root path/to/coco/val2017     --ann_file path/to/annotations/captions_val2017.json     --num_samples 1500     --device cuda
```
Outputs:
- predictions.json  
- Average token usage and complexity metrics in the console

### 5. Compare Baseline (Fixed Tokens) vs Adaptive (ATS)
```bash
python adaptive_smolvlm.py     --mode compare     --coco_root path/to/coco/val2017     --ann_file path/to/annotations/captions_val2017.json     --num_samples 1500
```
Outputs:
- baseline_predictions.json  
- adaptive_predictions.json  

### 6. Evaluate Caption Quality (CIDEr, BLEU-4, METEOR, SPICE)
```bash
python evaluate_coco.py     --mode evaluate     --ann_file path/to/annotations/captions_val2017.json     --baseline_pred baseline_predictions.json
```

### 7. Full Comparison (Metrics + Plots + Reports)
```bash
python evaluate_coco.py     --mode compare     --ann_file path/to/annotations/captions_val2017.json     --baseline_pred baseline_predictions.json     --adaptive_pred adaptive_predictions.json
```
Generates:
- baseline_metrics.json  
- adaptive_metrics.json  
- comparison.png  
- complexity_distribution.png  
- detailed_report.txt  

---

## Interpretation Summary
- ~20% reduction in visual tokens with ATS  
- Minor performance drop across caption metrics  
- Complexity components (edge, texture, semantic richness) influence token allocation  
- Visualization plots help analyze efficiency–quality tradeoff  

---
