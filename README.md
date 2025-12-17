# Earthquake Significance Prediction

This project implements machine learning models to predict the **significance** of earthquakes based on various geological features. It compares the performance of traditional regression models (Decision Tree, Random Forest, XGBoost) with a Deep Learning approach using a Multi-Layer Perceptron (MLP) and a baseline Linear Ridge Regression.

**Contributors:** Vu Hai Nam Nguyen, Gia Phuc Tran, Anderson Zhang, Leo Chung

## Project Overview

The goal is to predict the `sig` (significance) score of an earthquake using features such as magnitude, depth, and location. The workflow includes:

1.  **Data Loading:** Fetching earthquake data directly from Kaggle.
2.  **Preprocessing:**
    * Feature selection (`magnitude`, `depth`, `cdi`, `mmi`, etc.).
    * Coordinate transformation (Latitude/Longitude to Cartesian coordinates).
    * Data splitting (Train/Validation/Test).
    * Feature scaling using `RobustScaler` and `PowerTransformer` (only for MLP and Linear Regression).
3.  **Modeling:**
    * **Tree-Based Models:** Decision Tree, Random Forest, XGBoost.
    * **Deep Learning:** PyTorch-based Regression MLP.
    * **Linear Regression:** Linear Ridge Regression.
4.  **Evaluation:** Comparing models using MSE, RMSE, and $R^2$ scores.

## Dataset

The dataset used is the **Global Earthquake Dataset (1995-2023)** from Kaggle.
* **Source:** [warcoder/earthquake-dataset](https://www.kaggle.com/datasets/warcoder/earthquake-dataset)
* **Target Variable:** `sig` (Significance score of the earthquake).

## Prerequisites

To run this code, you need Python installed along with the following libraries:

* Python 3.x
* PyTorch
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* XGBoost
* Plotly
* Kagglehub

## How to Run

### Installation

1.  Download the notebook file (and this repository if applicable).

2.  **Option 1 - Using Conda with `environment.yml` (recommended for Conda users):**

    ```bash
    conda env create -f environment.yml
    conda activate <env-name>
    ```

    Replace `<env-name>` with the environment name specified inside `environment.yml`.

3.  **Option 2 - Using pip (e.g., in a virtualenv):**

    First, make sure you have `requirements.txt` available, then run:

    ```bash
    pip install -r requirements.txt
    ```


### Run the program
1. Run the .ipynb files in Jupyter Notebook, Google Cobal, or Visual Studio Code (installed jupyter extension)

2. There are two .ipynb files
    1. The file **Earthquake_Sig_Evaluator_Linear_MLP.ipynb** includes the Ridge Regression and the MLP model. 
    2. The file **Earthquake_Sig_Evaluator_Trees.ipynb** includes the Decision Tree, Random Forest and XGBoost Tree.

3. The file will automatically download required dataset from Kaggle when you run the cell **Load Dataset**

3. If you want to modify the hyperparameters of the models, you can go to the cell with the heading **Hyperparameters**

4. You can find the results in the cell with the heading which includes the word **Evaluation**
