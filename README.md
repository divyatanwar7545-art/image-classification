# Image Classification Project – Handwritten Digit Recognition

## Overview

This project implements an **Image Classification system** using Machine Learning to recognize handwritten digits (0–9).
The model is trained using the **Digits dataset** available in Scikit-learn and demonstrates the complete Machine Learning workflow including:

* Data loading
* Data exploration
* Data visualization
* Preprocessing
* Model training
* Model comparison
* Evaluation
* Live prediction

The project compares multiple machine learning models and automatically selects the best-performing model.

---

## Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Scikit-learn

---

## Dataset

The project uses the **Digits dataset from Scikit-learn**.

Dataset details:

* Total Images: **1797**
* Image Size: **8 × 8 pixels**
* Features per image: **64**
* Classes: **Digits 0 – 9**

Each image is a grayscale representation of a handwritten digit.

---

## Machine Learning Models Used

The project trains and compares the following models:

1. Support Vector Machine (SVM – RBF Kernel)
2. K-Nearest Neighbors (KNN)
3. Random Forest Classifier

The best model is automatically selected based on **accuracy**.

---

## Project Workflow

1. Load dataset using Scikit-learn
2. Explore data using Pandas
3. Visualize images and dataset statistics
4. Normalize pixel values
5. Split dataset into training and testing sets
6. Train multiple ML models
7. Compare model performance
8. Evaluate using confusion matrix and classification report
9. Perform predictions on new images

---

## Visualizations

The project generates multiple visual outputs:

### Data Exploration

* Sample digit images
* Class distribution
* Average image per digit
* Pixel intensity histogram
* Pixel correlation heatmap

Saved as:

01_data_exploration.png

---

### Model Evaluation

* Model accuracy comparison
* Confusion matrix
* Correct vs incorrect predictions

Saved as:

02_model_evaluation.png

---

### Live Predictions

Random test images are used to demonstrate model predictions with confidence scores.

Saved as:

03_live_predictions.png

---

## How to Run the Project

### 1 Install dependencies

pip install numpy pandas matplotlib scikit-learn

### 2 Run the program

python image_classification.py

---

## Example Output

* Model comparison results
* Best performing model
* Accuracy score
* Classification report
* Prediction visualizations

Example:

Best Model : SVM (RBF)
Accuracy : ~98%

---

## Learning Outcomes

This project demonstrates:

* Machine Learning pipeline
* Image preprocessing
* Feature normalization
* Model comparison
* Data visualization
* Classification evaluation techniques

---

## Author

Divya
