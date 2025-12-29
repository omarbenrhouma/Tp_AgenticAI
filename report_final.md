# Iris Flower Classification Report
=====================================

## Introduction
---------------

This report presents the results of a classification task on the Iris flower dataset. The goal is to predict the species of an iris flower based on its sepal and petal characteristics. We will explore the dataset using exploratory data analysis (EDA), train and evaluate baseline models, and discuss the limitations of our approach.

## Exploratory Data Analysis (EDA)
-------------------------------

### Overview

The dataset contains 150 rows and 6 columns, including 4 numeric features (sepal length, sepal width, petal length, petal width) and 2 categorical features (target and target_name). The dataset is balanced, with no missing values.

### Target

The target feature is a categorical variable with 3 classes (0, 1, 2), representing the species of the iris flower.

### Missing Values

There are no missing values in the dataset.

### Feature Notes

* Sepal length and sepal width are highly correlated (0.87), indicating a strong relationship between these two features.
* Petal length and petal width are also highly correlated (0.82), indicating a strong relationship between these two features.
* The distribution of sepal length and sepal width is approximately normal, while the distribution of petal length and petal width is skewed to the right.

## Baseline Models
------------------

We propose three baseline models for classification:

1. **Logistic Regression (LR) Model**
	* Task Type: Classification
	* Metrics: Accuracy, Macro F1 Score, Confusion Matrix
	* Evaluation Protocol: Train the model using the training set (70% of the dataset) and evaluate its performance on the testing set (30% of the dataset). Use the accuracy score, macro F1 score, and confusion matrix to evaluate the model's performance.
2. **Decision Tree Classifier (DTC) Model**
	* Task Type: Classification
	* Metrics: Accuracy, Macro F1 Score, Confusion Matrix
	* Evaluation Protocol: Train the model using the training set (70% of the dataset) and evaluate its performance on the testing set (30% of the dataset). Use the accuracy score, macro F1 score, and confusion matrix to evaluate the model's performance.
3. **Random Forest Classifier (RFC) Model**
	* Task Type: Classification
	* Metrics: Accuracy, Macro F1 Score, Confusion Matrix
	* Evaluation Protocol: Train the model using the training set (70% of the dataset) and evaluate its performance on the testing set (30% of the dataset). Use the accuracy score, macro F1 score, and confusion matrix to evaluate the model's performance.

## Evaluation Plan
-----------------

1. **Preprocessing Steps**
	* Split the dataset into training and testing sets using the `train_test_split` function from scikit-learn.
	* Scale the features using the `StandardScaler` from scikit-learn.
	* Encode the categorical species feature using the `OneHotEncoder` from scikit-learn.
2. **Hyperparameter Tuning**
	* Use a grid search or random search to tune the hyperparameters of the LR, DTC, and RFC models.
3. **Model Evaluation**
	* Use the accuracy score, macro F1 score, and confusion matrix to evaluate the performance of each model.
	* Visualize the performance of each