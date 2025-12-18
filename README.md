# Housing Price Prediction using Machine Learning

## 📌 Overview

This project implements a **complete machine learning pipeline to predict median house prices** based on geographic, demographic, and housing characteristics. The solution is built on the California Housing dataset and relies on a **Random Forest Regressor**, selected as the best-performing model after evaluation.

The project demonstrates **real-world ML practices**, including feature engineering, scaling, categorical encoding, and safe inference.

---

## 🧠 Model Description

* **Algorithm**: Random Forest Regressor
* **Preprocessing**:

  * Feature engineering (custom ratios)
  * One-Hot Encoding for categorical variables
  * Standardization using `StandardScaler`
* **Target Variable**: `median_house_value`

The trained objects:

* `best_forest` → trained Random Forest model
* `scaler` → fitted `StandardScaler`

Both must be reused together for inference.

---

## 📊 Features Used by the Model

The model was trained with the following **exact feature set**:

### 🔹 Numerical Features

| Feature            | Description                |
| ------------------ | -------------------------- |
| longitude          | Longitude of the district  |
| latitude           | Latitude of the district   |
| housing_median_age | Median age of houses       |
| total_rooms        | Total number of rooms      |
| total_bedrooms     | Total number of bedrooms   |
| population         | Population of the district |
| households         | Number of households       |
| median_income      | Median household income    |

### 🔹 Engineered Features

| Feature         | Formula                      | Meaning                     |
| --------------- | ---------------------------- | --------------------------- |
| bedrooms_radio  | total_bedrooms / total_rooms | Bedroom density             |
| household_rooms | total_rooms / households     | Average rooms per household |

### 🔹 Categorical Features (One-Hot Encoded)

The original `ocean_proximity` variable is encoded as:

* `<1H OCEAN`
* `INLAND`
* `ISLAND`
* `NEAR BAY`
* `NEAR OCEAN`

⚠️ **Exactly one category must be set to 1**, the others to 0.

---

## 🚀 Example: Price Prediction

### 1️⃣ Create a new sample

```python
import pandas as pd

new_sample = pd.DataFrame({
    'longitude': [-122.23],
    'latitude': [37.88],
    'housing_median_age': [41],
    'total_rooms': [880],
    'total_bedrooms': [129],
    'population': [322],
    'households': [126],
    'median_income': [8.3252],

    # One-Hot Encoding
    '<1H OCEAN': [0],
    'INLAND': [0],
    'ISLAND': [0],
    'NEAR BAY': [0],
    'NEAR OCEAN': [1],

    # Engineered features
    'bedrooms_radio': [129 / 880],
    'household_rooms': [880 / 126],
})
```

### 2️⃣ Apply preprocessing and predict

```python
# Ensure correct feature order
new_sample = new_sample[scaler.feature_names_in_]

# Scale features
new_sample_s = scaler.transform(new_sample)

# Predict price
predicted_price = best_forest.predict(new_sample_s)[0]

print(f"Predicted median house value: ${predicted_price:,.2f}")
```

### 🧾 Example Output

```
Predicted median house value: $434,204.21
```

*(Values depend on the trained model and data distribution.)*

---

## 🛠️ Requirements

* Python 3.9+
* pandas
* numpy
* seaborn
* scikit-learn
* matplotlib

---

## 📁 Project Structure

```
HousePricePrediction/
├── app_final.ipynb       # Jupyter Notebook with the full pipeline
├── data/
│   └── housing.csv       # Dataset used for training and testing
└── README.md             # Project documentation
```

---

## ✅ Best Practices & Notes

* Feature names **must exactly match** those used during training.
* Always reuse the trained `scaler`.
* Do not modify feature order before scaling.
* For production, prefer an sklearn `Pipeline` to avoid manual errors.

---

## How to Use

1. Clone the repository and navigate to the project directory.
2. Ensure you have Python installed along with the required libraries:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
3. Open the Jupyter Notebook `app_final.ipynb` and run the cells step by step.

## Dataset
The dataset used in this project is the California housing dataset, which contains information about various features of houses in California, such as location, number of rooms, and median income.

---

📄 License

This project is provided for educational and demonstration purposes.

👤 Author

Machine Learning project developed as part of a data science learning journey.