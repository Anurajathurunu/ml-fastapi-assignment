# Iris Flower Classification API

This project is a FastAPI application that serves a machine learning model for predicting the species of an iris flower.

## Problem Description

[cite_start]The goal is to classify iris flowers into one of three species: setosa, versicolor, or virginica, based on four features: sepal length, sepal width, petal length, and petal width[cite: 16, 17].

## Model Choice

A Logistic Regression model was chosen for this problem. [cite_start]It is a simple, effective, and widely used classification algorithm that is well-suited for this type of problem[cite: 33, 127].

## How to Run the Application

1.  **Clone the repository.**
2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
3.  **Train the model:**
    ```bash
    python model_dev.py
    ```
4.  **Run the FastAPI app:**
    ```bash
    uvicorn main:app --reload
    ```
5.  **Access the API documentation** by visiting `http://localhost:8000/docs` in your browser[cite: 120, 142].

## API Usage Examples

### Health Check

```bash
curl http://localhost:8000/