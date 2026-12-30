# Project
Brain Tumor MRI Detection

# Brain Tumor MRI Detection

## Project Overview

Brain Tumor MRI Detection is a deep learning-based project that classifies brain MRI images into four categories: Glioma, Meningioma, No Tumor, and Pituitary.

The project uses the **EfficientNet-B0** deep learning architecture with PyTorch to analyze MRI images and predict the possible tumor category. A Streamlit web application is developed to allow users to upload MRI images and view the model's predictions.

## Objectives

- To develop a deep learning model for brain MRI image classification.
- To classify MRI images into four different categories.
- To display prediction results and confidence scores.
- To use Grad-CAM for visual explanation of model predictions.
- To deploy the trained model through a user-friendly web application.

## Technologies Used

- Python
- PyTorch
- Torchvision
- EfficientNet-B0
- Streamlit
- NumPy
- Matplotlib
- OpenCV
- Google Colab

## Classification Categories

The model identifies the following four classes:

1. Glioma
2. Meningioma
3. No Tumor
4. Pituitary

## Model Details

- **Model Architecture:** EfficientNet-B0
- **Pretrained Weights:** ImageNet
- **Framework:** PyTorch
- **Input Image Size:** 224 × 224 pixels
- **Number of Classes:** 4
- **Optimizer:** AdamW
- **Loss Function:** Cross Entropy Loss
- **Epochs:** 8

## Features

- Upload brain MRI images through a web interface.
- Predict the category of the uploaded MRI image.
- Display the predicted class and confidence score.
- Show probability scores for all four categories.
- Grad-CAM explainability to visualize image regions influencing model predictions.
- Model evaluation using accuracy, precision, recall, F1-score, confusion matrix, and ROC curve.

## Project Structure

```text
BrainTumor-AI/
│
├── app.py
├── requirements.txt
├── README.md
├── BrainTumor_AI.ipynb
└── best_efficientnet_b0_brain_tumor.pth
```

## Installation and Setup

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

2. Open the project folder:

```bash
cd BrainTumor-AI
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

5. Open the local URL displayed in the terminal to access the application.

## Deployment

The application is designed for deployment using **Streamlit Community Cloud**. The GitHub repository is connected to Streamlit to host the application online.

## Disclaimer

This project is developed for educational and research purposes only. It is not clinically validated and should not be used as a substitute for professional medical diagnosis or treatment.

## Author

Developed as an academic project on Brain Tumor MRI Detection using Deep Learning.
