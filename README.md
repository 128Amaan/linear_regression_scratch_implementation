# Linear Regression From Scratch

A complete implementation of **Simple Linear Regression** from scratch using **NumPy**, without relying on machine learning libraries for model training.

The project demonstrates how gradient descent works internally by implementing the complete learning algorithm manually and then validating the results against Scikit-Learn's `LinearRegression`.

---

## Features

* Load and preprocess the USA Housing dataset
* Feature normalization using Mean and Standard Deviation
* Manual implementation of

  * Prediction Function
  * Mean Squared Error (Cost Function)
  * Gradient Descent
* Train the model using Gradient Descent
* Visualize the training process
* Compare results with Scikit-Learn's implementation

---

## Dataset

Dataset used: **USA_Housing.csv**

* **Feature:** `Avg. Area House Age`
* **Target:** `Price`

Only a single feature is used to implement **Simple Linear Regression**.

---

## Mathematical Model

Prediction equation:

[
\hat{y}=wx+b
]

Cost Function (Mean Squared Error):

[
J(w,b)=\frac{1}{m}\sum_{i=1}^{m}(\hat{y_i}-y_i)^2
]

Gradient Descent Update Rules:

[
w=w-\alpha\frac{\partial J}{\partial w}
]

[
b=b-\alpha\frac{\partial J}{\partial b}
]

where

* (w) = weight
* (b) = bias
* (\alpha) = learning rate

---

## Training Configuration

| Parameter     | Value              |
| ------------- | ------------------ |
| Learning Rate | 0.01               |
| Epochs        | 1000               |
| Cost Function | Mean Squared Error |
| Optimization  | Gradient Descent   |

---

## Results

### 1. Cost Reduction During Training

The cost decreases rapidly during the initial epochs and gradually converges, demonstrating that Gradient Descent successfully minimizes the loss function.

<p align="center">
<img src="photos\cost_vs_epoch_graph.png" width="700">
<img src="photos\cost_vs_epoch_values.png" width="700">
</p>

---

### 2. Actual vs Predicted Values

The regression line closely follows the distribution of the original data, indicating that the model has learned the relationship between the feature and target variable.

<p align="center">
<img src="photos\actual_vs_predicted_graph.png" width="700">
</p>

---

### 3. Comparison with Scikit-Learn

The learned parameters from the custom implementation closely match those obtained using Scikit-Learn's `LinearRegression`, validating the correctness of the implementation.

<p align="center">
<img src="photos\comparison.png" width="700">
</p>

---

## Project Structure

```text
Linear-Regression-From-Scratch/
│
├── USA_Housing.csv
├── linear_regression.ipynb
├── requirements.txt
├── README.md
│
└── photos/
    ├── cost_vs_epochs.png
    ├── actual_vs_predicted.png
    └── sklearn_comparison.png
```

---

## Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Scikit-Learn (used only for verification)

---

## Learning Outcomes

This project demonstrates:

* Data preprocessing
* Feature normalization
* Vectorized computations with NumPy
* Linear Regression fundamentals
* Mean Squared Error
* Gradient Descent optimization
* Model evaluation
* Comparison with industry-standard implementations

---

## Future Improvements

* Multiple Linear Regression
* Train/Test Split
* R² Score and MAE Evaluation
* Polynomial Regression
* Mini-Batch Gradient Descent
* Stochastic Gradient Descent

---


