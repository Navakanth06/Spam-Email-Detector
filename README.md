# Spam Email Detector

## Project Overview

This project is a Machine Learning based Spam Email Detection System that classifies emails as Spam or Not Spam.

The project uses text preprocessing techniques and a Multinomial Naive Bayes classifier to detect spam messages.

## Dataset

The dataset contains email messages and their labels.

### Columns

- message → Email text
- label → Spam (1) or Not Spam (0)

### Labels

- 1 = Spam
- 0 = Not Spam

## Technologies Used

- Python
- Pandas
- Scikit-learn

## Text Preprocessing

The email messages are converted into numerical features using CountVectorizer.

CountVectorizer converts text data into numerical vectors so that Machine Learning models can process the data.

## Machine Learning Model

The project uses the Multinomial Naive Bayes (MultinomialNB) classification algorithm.

### Workflow

1. Load dataset
2. Convert text into numerical vectors
3. Split dataset into training and testing sets
4. Train the model
5. Predict spam or not spam
6. Evaluate model performance

## Evaluation Metrics

The model is evaluated using:

- Accuracy
- Confusion Matrix
- Precision
- Recall
- F1 Score

## Results

### Example Prediction

Input Message:

Congratulations! You won a free gift

Prediction:

Spam

### Model Accuracy

Accuracy Achieved: 83.33%

## Project Structure

- spam_data.csv
- spam_predictions.csv
- spam_detector.py
- README.md
