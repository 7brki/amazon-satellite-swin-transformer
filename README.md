# 🌍 Amazon Rainforest Satellite Imagery Classification using Swin Transformer & Asymmetric Loss (ASL)

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/brkiii/amazon-satellite-radar)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)

An end-to-end multi-label remote sensing and spatial data science project designed to detect 17 distinct atmospheric and ecological conditions in the Amazon rainforest simultaneously from satellite imagery.

---

## 🚀 Live Demo
The trained model is deployed on Hugging Face Spaces with a clean Gradio web interface. You can upload any multi-spectral or standard RGB satellite crop to see the model infer in real-time.

👉 **[Live Web Interface Link](https://huggingface.co/spaces/brkiii/amazon-satellite-radar)**

---

## 🛠️ Technical Architecture & Innovations

Unlike traditional CNN approaches (e.g., ResNet, EfficientNet) trained on generic consumer datasets like ImageNet, this architecture leverages state-of-the-art vision mechanisms optimized for complex spatial context:

### 1. Spatial Attention (Swin Transformer V1)
Utilizes `swin_tiny_patch4_window7_224` as the backbone feature extractor. The shifted window attention mechanism effectively captures long-range spatial correlations and geometric structures (such as linear road patterns, river bends, and blocky agricultural boundaries) that localized convolutional kernels often fail to extract.

### 2. Asymmetric Loss (ASL) for Severe Class Imbalance
Standard Binary Cross Entropy (BCE) fails heavily on multi-label earth observation data due to the dominance of frequent classes (e.g., `primary`, `clear`) over rare but critical ecological indicators (e.g., `slash_burn`, `blow_down`, `artisinal_mine`). 
By implementing **Asymmetric Loss (ASL)**, the network dynamically down-weights easy negative spatial samples, forcing the gradient descent to focus entirely on learning high-frequency details of rare classes.

---

## 📈 Results

* **Kaggle leaderboard F2-score:** `0.92299` (private leaderboard, after 2 epochs of training)

### Sanity check on an outside image
As a quick qualitative check, I ran the model on a textbook remote sensing image that is not part of the Kaggle dataset. It assigned high confidence to the expected labels: `clear` (0.94), `road` (0.93), `habitation` (0.90), `primary` (0.85), `agriculture` (0.82). This is a single example, not a systematic evaluation.

---

## 📁 Repository Structure

```text
├── app.py                # Gradio application script for deployment
├── requirements.txt      # Deployment and local dependencies
├── README.md             # Core project documentation
└── notebooks/
    └── amazon_satellite_analysis.ipynb  # End-to-end training and optimization notebook
```

---

## 📦 Installation & Local Usage

1. Clone the repository:
   ```bash
   git clone https://github.com/7brki/amazon-satellite-swin-transformer.git
   cd amazon-satellite-swin-transformer
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the Gradio interface locally:
   ```bash
   python app.py
   ```

---

## 🔬 Dataset Acknowledgements
The dataset used is from the **"Planet: Understanding the Amazon from Space"** Kaggle competition. It contains high-resolution satellite imagery chips covering the Amazon basin, manually labeled by remote sensing experts into 17 co-occurring classes spanning atmospheric conditions, land cover, and land use types
To run this project, download the pre-trained weights (swin_amazon_beyni.pth) from the release section or the project link
