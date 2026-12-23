# Machine Learning Methods

This repository contains laboratory work for the university course **Machine Learning Methods** (Методы машинного обучения) at BSUIR. The labs follow the usual path of the subject: Python for data work, exploratory analysis, classical supervised and unsupervised models, then neural networks for images and text.

Each folder is one lab. Notebooks hold the solution, plots, and printed metrics. Later labs also keep the raw dataset, a pipeline script, and a written report.

## Repository layout

| Path | Contents |
| --- | --- |
| `LR1/` | Python types, functions, and OOP |
| `LR2/` | Exploratory data analysis |
| `LR3/` | Linear regression and gradient descent |
| `lw4/` | Binary classification |
| `lw5/` | Decision tree from scratch |
| `lw6/` | Gradient boosting |
| `lw7/` | Clustering |
| `lw8/` | Convolutional neural network |
| `lw9/` | Recurrent networks for text |
| `data/` | Shared tabular data used by labs 2 and 3 |

## Labs

### Lab 1. Python fundamentals

The first lab is a set of small programs that practice the language tools later used in data work.

- **Part 1** works with built-in types: primes in a range, vowel and consonant counts, list cleanup and sorting, a character-frequency dictionary, a confectionery menu over a nested dictionary, and splitting text into a tuple of words.
- **Part 2** wraps the same style of tasks in functions and `try` / `except` / `finally`: palindrome check, type-dependent processing of a tuple, list, number, or string, filling a square matrix around the main diagonal, and an explicit exception demo.
- **Part 3** covers classes: a calculator, an `Alphabet` class, inheritance with overridden `draw` methods for stationery, and a custom class with instance, static, and class methods.

### Lab 2. Exploratory data analysis

The project is an EDA of the Car Price dataset: 205 car listings and 26 columns, with `price` as the target.

The notebook loads the CSV, checks missing values, computes descriptive statistics, and plots histograms, boxplots, and a correlation heatmap. Outliers outside the 1.5 IQR fences are replaced with the column median, so the 205 rows stay in the table. New features are added (brand, power-to-weight, average fuel consumption), binary and ordinal categories are encoded, and unordered categories get one-hot columns. Numeric features are then scaled with min–max and standardization. Price, horsepower, and engine size are right-skewed; width, weight, engine size, length, wheelbase, and horsepower move with price, while fuel economy moves the other way.

### Lab 3. Gradient descent

The project trains a linear model that predicts car price from five standardized features of the same Car Price table: engine size, horsepower, curb weight, width, and highway MPG.

Gradient descent is written by hand. Full-batch descent with learning rate 0.1 reaches training RMSE about 3381 and \(R^2\) about 0.82. Several learning rates are compared: values from 0.05 to 0.2 reach the same floor, a very small rate stops early, and 0.25 diverges. Stochastic descent is then compared with full descent on one MSE plot. Variant 1 is odd, so the last step adds an L2 penalty over 20 values of \(\lambda\) and plots how the weights shrink toward a constant mean-price model.

### Lab 4. Binary classification

The project predicts bank customer churn on the Kaggle Churn Modelling table: 10 000 clients, target `Exited`. About 80% of clients stayed, so the evaluation uses precision, recall, F1, and ROC AUC together with accuracy.

Identifiers and surnames are dropped, categories are encoded, and numeric columns are standardized on the training split only. Logistic regression, SVM, and a CART tree are trained and compared with a confusion matrix, precision, recall, F1, and ROC AUC. On the test set SVM has the highest accuracy (0.863) and F1 of the churn class (0.536); CART has the highest AUC (0.842). Logistic regression stays close to the majority-class baseline and misses most leavers.

### Lab 5. Decision tree

The project builds a CART classifier by hand for the same churn task.

Gini impurity, information gain, split search, and stopping rules (`max_depth=5`, `min_samples_leaf=3`) are written by hand. The grown tree has 27 internal nodes and 28 leaves. On the test split it reaches accuracy 0.859 and churn-class F1 0.545. Predictions match `sklearn.tree.DecisionTreeClassifier` with the same settings on all 7000 training rows and 3000 test rows.

### Lab 6. Gradient boosting

The project classifies telecom churn on the Telco Customer Churn table (7043 clients). The odd variant uses gradient boosting.

The table is cleaned (`TotalCharges` blanks, dropped `customerID`), encoded, and split with stratification. A baseline `GradientBoostingClassifier` is scored with accuracy, precision, recall, F1, and a confusion matrix; the metrics are also recomputed from the matrix by hand. `GridSearchCV` then searches `n_estimators`, `learning_rate`, and `max_depth` by F1 of the churn class. The tuned model (`learning_rate=0.1`, `max_depth=2`, `n_estimators=200`) stays close to the baseline (test F1 0.579 vs 0.581). A second grid shows how F1 changes with the number of trees and the learning rate.

### Lab 7. Clustering

The project groups 167 countries by nine socio-economic indicators, with no class label.

The country name is dropped, missing values are checked, IQR outliers are inspected and kept, and the nine features are standardized. PCA and t-SNE are used as 2D views; clustering itself runs in the original standardized space. \(k\)-means is fit for \(k=2\ldots10\). The elbow, silhouette, Calinski–Harabasz, and Davies–Bouldin scores do not pick one \(k\); the working choice is \(k=3\), which reads as poorer, middle, and richer countries. Ward hierarchical clustering and DBSCAN are then compared with \(k\)-means using the same internal scores and the adjusted Rand index.

### Lab 8. Convolutional neural network

The project classifies CIFAR-10 images (32×32 colour pictures, 10 classes) with a CNN in TensorFlow/Keras.

A baseline net uses three convolutions, pooling, a dense layer, and dropout. An improved net adds more filters, `BatchNormalization`, a smaller Adam step, and a larger batch. After 15 epochs the baseline test accuracy is 0.683 and the improved net reaches 0.779. Adam, AdamW, and AMSGrad are also implemented as explicit update steps and compared on a small quadratic problem, so weight decay and the AMSGrad second-moment cap are visible separately from the CNN run.

### Lab 9. Recurrent networks

The project classifies IMDB movie reviews as positive or negative.

Reviews are mapped to the 10 000 most frequent words, padded, and passed through an embedding layer into SimpleRNN, LSTM, or GRU with the same hidden size. After 6 epochs the test scores are:

| Model | Accuracy | F1 |
| --- | --- | --- |
| SimpleRNN | 0.794 | 0.776 |
| LSTM | 0.809 | 0.785 |
| GRU | 0.870 | 0.871 |

GRU is the strongest of the three. A second LSTM run with a shorter sequence, a wider embedding, a larger batch, and a smaller learning rate stays close to the first LSTM (accuracy 0.808, F1 0.786).

## How to run

Labs 1–7 are Jupyter notebooks. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook
```

Open the notebook of the lab you need and run the cells from top to bottom.

Labs 8 and 9 also need TensorFlow. They were run in Google Colab; `lw8/main.py` and `lw9/main.py` are the same solutions as the notebooks:

```sh
pip install tensorflow
python lw8/main.py
python lw9/main.py
```
