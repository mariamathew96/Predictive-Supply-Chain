# Predictive Logistics & Supply Chain Risk Engine 

> **A Machine Learning Solution to Predict Late Logistics Shipments and Mitigate Financial Risk.**

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.2+-orange.svg)
![Random Forest](https://img.shields.io/badge/Model-Random_Forest-success.svg)

## Business Objective

In modern e-commerce, **late deliveries directly erode customer lifetime value (LTV)** and incur direct financial penalties. This project aims to predict which supply chain orders will miss their estimated delivery dates *at the precise moment of checkout*.

By building an early warning risk engine, the logistics team can proactively intervene (e.g., expedited routing, priority sorting, or automated customer support outreach) before the SLA is breached.

###  Simulated Financial Impact
The machine learning pipeline does not just output mathematical metrics—it simulates operations:
- **True Positives (TP):** We intervene correctly, saving a high penalty (e.g., $15) at a smaller intervention cost (e.g., $3).
- **False Positives (FP):** We intervene unnecessarily, losing the intervention cost.
- **Optimization Strategy:** The Random Forest's threshold is optimized to ensure the Net Savings equation strictly remains positive:
  `Net Savings = (TP * ($15 - $3)) - (FP * $3)`

---

## Architecture & Data Engineering Loop

The project processes the **Brazilian E-Commerce Public Dataset by Olist**, merging over 5 relational tables into a unified predictive vector.I downloaded this dataset from https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce.

Used Datasets: olist_customers_dataset.csv, olist_order_items_dataset.csv,olist_orders_dataset.csv, olist_products_dataset.csv, olist_sellers_dataset.csv

### 1. Data Pipeline
- **Relational Merges:** Joining `Orders`, `Items`, `Products`, `Customers`, and `Sellers` via foreign keys.
- **Structural Imputation:** Resolving missing product dimensions and unknown categorical variables using median/mode strategies to maintain distributions.
- **Timestamp Filtering:** Isolating corrupt records (e.g., delivered before purchased) and extracting chronological deltas.

### 2. Feature Engineering (Strictly Pre-Checkout)
To prevent **target leakage**, all features strictly rely on data available exactly when the customer clicks "checkout":
- **Temporal Vectors:** `purchase_hour`, `purchase_day_of_week`.
- **Geospatial Corridors:** `is_interstate` flag determining if the fulfillment center state mismatches the destination state.
- **SLA Metrics:** `estimated_delivery_days` calculated dynamically.
- **Logistics Proxies:** `product_volume_cm3` and `product_weight_g`.
- **Target Variable (`is_late`):** Binary label assigned if the actual delivery timestamp exceeded the estimated boundary.

---

## Machine Learning Engine

A scalable `scikit-learn` pipeline is deployed to normalize the engineered schema and train the predictor.

1. **Preprocessing Pipeline:**
   - `StandardScaler` for continuous weight/volume boundaries.
   - `OneHotEncoder` for spatial (State codes) and category variables.
2. **Modeling Engine:**
   - `RandomForestClassifier` utilizing class weights to handle the natural imbalance of late vs. on-time deliveries.
3. **Telemetry & Validation:**
   - Classification matrices logged to evaluate Precision vs. Recall tradeoffs.
   - AUC-ROC tracking to measure class separation.
   - Output feature importance to advise business stakeholders on what drives delays (e.g., is volume more dangerous than cross-state shipping?).

---

## Repository Structure

```text
├── data/
│   ├── raw/             # Place Kaggle CSVs here
│   └── processed/       # Automated pipeline output (model_data.csv)
├── src/
│   ├── data_pipeline.py # Relational merge, clean, and feature engineer
│   └── model.py         # Sklearn pipeline, RF training, Financial Sim
├── notebooks/           # Jupyter sandboxes for EDA
├── outputs/             # Telemetry: metrics.json, feature_importance.png
└── requirements.txt     # Python environment dependencies
```

---

## Getting Started

1. **Clone & Environment**:
   ```bash
   git clone https://github.com/your-username/predictive-supply-chain.git
   cd predictive-supply-chain
   pip install -r requirements.txt
   ```

2. **Acquire Data**:
   Download the [Olist Dataset on Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and extract the CSVs into `data/raw/`.

3. **Execute Data Engineering Pipeline**:
   ```bash
   python src/data_pipeline.py
   ```

4. **Train Model & Run Financial Simulation**:
   ```bash
   python src/model.py
   ```

*Check the `outputs/` folder for your generated JSON reports and visual importance charts.*
