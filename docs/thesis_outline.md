# Thesis Table of Contents

## Defect Segmentation Pipeline: CNN vs Transformer Architectures on MVTec AD

---

## Part I — Research and Experimental Comparison

### 1. Introduction
- 1.1 Context and Motivation
- 1.2 Problem Statement and Research Questions
- 1.3 Thesis Structure

### 2. Background
- 2.1 Convolutional Neural Networks for Segmentation
- 2.2 The Transformer and Self-Attention
- 2.3 From NLP to Vision Transformers
- 2.4 Anomaly Detection in Manufacturing
- 2.5 Related Work

### 3. The Two Models
- 3.1 HRNet+OCR
  - 3.1.1 HRNet: Multi-Resolution Parallel Branches
  - 3.1.2 OCR: Object-Contextual Representations
- 3.2 SegFormer
  - 3.2.1 Mix Transformer Encoder (Hierarchical Stages, Efficient Attention, Mix-FFN)
  - 3.2.2 Lightweight MLP Decoder
- 3.3 Architectural Comparison

### 4. Dataset and Methodology
- 4.1 MVTec AD Dataset (Categories, Defect Types, Statistics)
- 4.2 Data Preparation (Splits, Augmentation, Normal Sample Inclusion)
- 4.3 Training Setup (Loss Function, Optimizer, Early Stopping)
- 4.4 Evaluation Metrics (IoU, Dice, Precision, Recall, AU-PRO, AU-ROC)
- 4.5 Computational Cost Metrics (Parameters, FLOPs, Latency, Memory)

### 5. Results and Analysis
- 5.1 Overall Segmentation Results (SegFormer vs HRNet+OCR)
- 5.2 Per-Category Comparison
- 5.3 MVTec Official Evaluation (AU-PRO, AU-ROC)
- 5.4 Computational Cost Comparison
- 5.5 Error Analysis (When Each Model Succeeds/Fails, Texture vs Object, Defect Size)
- 5.6 Discussion

---

## Part II — System Design and Deployment

### 6. Inference Pipeline
- 6.1 Architecture Overview (Router → Model Manager → Segmentation)
- 6.2 Category Router (MobileNetV3-Small, Confidence Thresholding)
- 6.3 Model Manager (Lazy Loading, LRU Cache)
- 6.4 Inspector (End-to-End Flow, Error Handling)

### 7. API and Deployment
- 7.1 REST API (FastAPI, Endpoints, Request/Response Format)
- 7.2 Docker Containerization (GPU Support, Volume Strategy)

---

### 8. Conclusion
- 8.1 Summary of Findings
- 8.2 Limitations and Future Work

### References

### Appendix
- A. Per-Category Results Tables
- B. Training Configuration
- C. Hardware and Software Specifications
