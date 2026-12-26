
# MaizeCare AI 🌽
### A Lightweight EfficientNet-B0 Framework for Maize Leaf Disease Classification

MaizeCare AI is a deep learning research project that develops and evaluates lightweight EfficientNet-B0-based models for the classification of maize leaf diseases.

The project investigates the integration of Efficient Channel Attention (ECA), MixStyle, and Weighted Focal Loss to improve classification performance and model efficiency across diverse maize leaf image datasets.

## 🎯 Project Objectives

- Develop lightweight deep learning models for maize leaf disease classification.
- Investigate the contribution of attention mechanisms and feature regularisation.
- Address class imbalance using Weighted Focal Loss.
- Compare the performance and computational efficiency of five experimental models.
- Develop a Streamlit application for practical maize leaf disease prediction.

## 🖥️ MaizeCare AI Application

MaizeCare AI provides an interactive Streamlit interface for maize leaf disease classification. Users can upload maize leaf images and explore predictions using five trained research models.

![MaizeCare AI Application](visuals/app_homepage.webp)

## 📊 Dataset

The research uses images from:

- PlantVillage
- PlantDoc

The datasets were processed and prepared for model development and evaluation.

**Classification task:** Four maize leaf disease categories.

Note: The original datasets are not included in this repository.

## 🧠 Model Architecture

The project uses EfficientNet-B0 as its primary backbone and investigates five experimental model configurations incorporating:

- Efficient Channel Attention (ECA)
- MixStyle
- Weighted Focal Loss

The experiments examine classification performance and computational efficiency.

## 📈 Key Result

The best-performing model achieved **97.78% classification accuracy** across the four target categories.

Further evaluation includes precision, recall, F1-score, confusion matrices, training behaviour and computational efficiency.

## 🛠️ Technologies Used

- Python
- PyTorch
- Torchvision
- EfficientNet-B0
- Streamlit
- Google Colab
- NumPy
- Pandas
- Matplotlib

## 📁 Repository Structure

```text
MaizeCare-AI/
│
├── 01_data_preprocessing.ipynb
├── 02_model_training.ipynb
├── 03_model_evaluation.ipynb
│
├── app.py
├── models.py
├── requirements.txt
├── .gitignore
│
├── results/
│   ├── Model performance metrics
│   ├── Classification reports
│   ├── Confusion matrices
│   └── Training summaries
│
└── visuals/
    ├── evaluation/
    ├── preprocessing/
    └── training/
```

## 🚀 Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/Jubriltechguy/MaizeCare-AI.git
cd MaizeCare-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the required model weights

The trained model weights and datasets are not included in this repository. Obtain the required files separately and place them in the appropriate local directories expected by the application.

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

## 📋 Research Workflow

1. Dataset preprocessing and preparation.
2. Development of five EfficientNet-B0 experimental configurations.
3. Model training and evaluation.
4. Comparative performance and computational analysis.
5. Deployment of the prediction interface using Streamlit.

## 👨‍💻 Author

**Ayodeji Jubril Alabi**

MSc Computer Science

GitHub: [@Jubriltechguy](https://github.com/Jubriltechguy)

## 📄 Disclaimer

This project is intended for academic research and educational purposes. Predictions should not be treated as a substitute for professional agricultural diagnosis.
