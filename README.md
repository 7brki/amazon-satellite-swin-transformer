# 🌍 Amazon Rainforest Satellite Imagery Classification with Swin Transformer & Asymmetric Loss

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/brkiii/amazon-satellite-radar)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)

Multi-label classification of Amazon satellite image chips: a fine-tuned Swin Transformer predicts which of 17 atmospheric and land-cover labels (such as `clear`, `primary`, `road`, `slash_burn`) appear in each image.

---

## 🚀 Live Demo

The trained model runs on Hugging Face Spaces with a Gradio interface. Upload an RGB satellite image crop to see the predicted labels.

👉 **[Open the live demo](https://huggingface.co/spaces/brkiii/amazon-satellite-radar)**

---

## 🛠️ Technical Architecture

### 1. Backbone: Swin Transformer
Uses an ImageNet-pretrained Swin Transformer (`swin_tiny_patch4_window7_224`), fine-tuned on the Amazon dataset. Its shifted-window attention models context across the whole image chip, which suits elongated structures such as roads, rivers and field boundaries.

### 2. Asymmetric Loss for class imbalance
With standard binary cross-entropy, frequent labels such as `primary` and `clear` dominate training, while rare ones such as `slash_burn`, `blow_down` and `artisinal_mine` get little signal. **Asymmetric Loss (ASL)** down-weights easy negative labels so that the model learns more from the rare classes.

---

## 📈 Results

* **Kaggle leaderboard F2-score:** `0.92299` (private leaderboard, after 2 epochs of training)

### Sanity check on an outside image
As a quick qualitative check, I ran the model on a textbook remote sensing image that is not part of the Kaggle dataset. It assigned high confidence to the expected labels: `clear` (0.94), `road` (0.93), `habitation` (0.90), `primary` (0.85), `agriculture` (0.82). This is a single example, not a systematic evaluation.

---

## 📁 Repository Structure

```text
├── app.py                # Gradio app used for the demo
├── requirements.txt      # Dependencies
├── README.md             # Project documentation
└── notebooks/
    └── amazon_satellite_analysis.ipynb  # Training and evaluation notebook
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

3. Download the trained weights (`swin_amazon_beyni.pth`) from the [Releases page](https://github.com/7brki/amazon-satellite-swin-transformer/releases) and place the file in the project folder.

4. Run the Gradio interface locally:
   ```bash
   python app.py
   ```

---

## 🔬 Dataset

The data comes from the Kaggle competition **[Planet: Understanding the Amazon from Space](https://www.kaggle.com/c/planet-understanding-the-amazon-from-space)**: satellite image chips of the Amazon basin, each labeled with any of 17 co-occurring classes covering atmospheric conditions, land cover and land use.
