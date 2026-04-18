# Part B: Business Case Analysis — Promotion Effectiveness

## B1 (a) — Problem Formulation

### Machine Learning Framing

**Target Variable:**  
Number of items sold per store per month (sales volume)

**Candidate Input Features:**

- Promotion type (Flat Discount, BOGO, Free Gift, Category-Specific, Loyalty Points)  
- Store size  
- Location type (urban / semi-urban / rural)  
- Monthly footfall  
- Customer demographics (age, income, preferences)  
- Local competition density  
- Historical sales data  
- Seasonality (month, holidays, festivals)  
- Pricing and inventory levels  

**Type of ML Problem:**  
Supervised Learning — Regression

**Justification:**  
Since the target (items sold) is a numerical value, this fits a regression problem. The idea is to use past data (stores, promotions, and their outcomes) to predict how many items might be sold in the future under different promotions. This can also help the company compare different promotion options and choose the one likely to perform best.

---

## B1 (b) — Choice of Target Variable

### Why Revenue is Not Ideal

- Revenue changes depending on pricing (for example, heavy discounts may increase sales but reduce revenue per item)  
- Different promotions affect pricing in different ways, so comparison becomes unfair  
- Expensive items can inflate revenue even if fewer units are sold  

### Why Items Sold is Better

- It directly shows how customers are responding to the promotion  
- It removes the confusion caused by pricing differences  
- It gives a clearer and more consistent way to compare promotions  

For example, a BOGO offer might significantly increase the number of items sold, even if total revenue doesn’t increase much. So if the goal is to understand promotion effectiveness, volume is more reliable.

### Broader Principle

In practice, choosing the right target variable is very important. Even a well-built model can give misleading results if we optimise for the wrong metric. The target should always match what the business actually wants to improve.

---

## B1 (c) — Alternative Modelling Strategy

### Problem with a Single Global Model

Using one model for all 50 stores may not work well because stores are quite different in terms of:

- Customer behaviour  
- Location type  
- Level of competition  

Because of this, the same promotion may perform very differently across stores.

### Proposed Approach: Segmented / Hierarchical Modelling

#### Option 1: Cluster-Based Models

- Group similar stores together (e.g., urban vs rural, high vs low footfall)  
- Build separate models for each group  

#### Option 2: Hierarchical (Multilevel) Models

- Use one overall model but allow store-level adjustments  
- This way, we capture both general trends and local differences  

#### Option 3: Store-Specific Models

- If enough data is available, build individual models for each store  

### Justification

In my view, a single global model would ignore important local differences. A more flexible approach helps capture how different stores respond to promotions, which should improve prediction accuracy and lead to better decisions.

### Recommended Approach

A combination of global learning and local adjustments (hierarchical modelling) is likely the best option, as it balances scalability with store-level customization.

---

## B2 — Data and EDA Strategy

---

### B2 (a) — Data Preparation and Joining Strategy

To build a useful dataset, the four tables (transactions, store attributes, promotion details, and calendar) need to be combined carefully.

**How to join the tables:**

- Start with the **transactions table** as the base, since it contains actual sales data  
- Join **store attributes** using `store_id`  
- Join **promotion details** using `promotion_id` or by matching store and date (depending on how promotions are recorded)  
- Join the **calendar table** using the transaction date to add features like weekends and festivals  

**Grain of the final dataset:**

One row should represent:  
**“One store in one month under a specific promotion”**

This level of aggregation makes sense because promotions are applied monthly and decisions are taken at store level.

**Aggregations to perform:**

- Total items sold (target variable)  
- Total revenue (for reference)  
- Number of transactions  
- Average basket size (items per transaction)  
- Average selling price  
- Total footfall (if available)  

These aggregations help summarise raw transaction data into meaningful features for modelling.

---

### B2 (b) — Exploratory Data Analysis (EDA)

Before building the model, I would perform the following analyses:

#### 1. Promotion Type vs Items Sold (Bar Chart)

- Compare average items sold across different promotion types  
- Look for which promotions generally perform better  

**Impact:**  
Helps understand if promotion type is a strong predictor and whether some promotions consistently outperform others.

---

#### 2. Sales Distribution (Histogram)

- Plot distribution of items sold across stores and months  
- Check for skewness or extreme values (outliers)  

**Impact:**  
If the data is highly skewed, I may apply transformations (like log scaling) or handle outliers before modelling.

---

#### 3. Store Type vs Performance (Box Plot)

- Compare sales across urban, semi-urban, and rural stores  

**Impact:**  
If there are clear differences, location type should be an important feature or even used for segmentation.

---

#### 4. Time-Based Trends (Line Chart)

- Plot monthly sales trends  
- Identify seasonality (festivals, holidays, peak months)  

**Impact:**  
Helps in adding time-based features (month, festival flag) and improves model accuracy.

---

#### 5. Correlation Analysis (Heatmap)

- Check relationships between numerical variables (footfall, transactions, sales, etc.)  

**Impact:**  
Helps identify strong predictors and remove redundant features.

---

### B2 (c) — Handling Imbalance in Promotions

Since 80% of transactions occur without any promotion, the dataset is imbalanced.

**How this affects the model:**

- The model may become biased towards “no promotion” cases  
- It may fail to properly learn the impact of different promotion types  
- Predictions for promotions could become less accurate  

**Steps to address this:**

- Use **sampling techniques** (oversample promotion cases or undersample non-promotion cases)  
- Add a **promotion flag feature** to clearly distinguish cases  
- Ensure proper **evaluation metrics** (not just overall accuracy, but performance across promotion types)  

This helps the model better understand and learn the effect of promotions despite the imbalance.

---

## B3 — Model Evaluation and Deployment

---

### B3 (a) — Train-Test Split and Evaluation Metrics

Since the data is time-based (monthly data over three years), I would split it **chronologically** rather than randomly.

**Train-test split approach:**

- Use the first ~2.5 years of data for training  
- Use the most recent ~6 months for testing  

This ensures the model is evaluated on “future” data, which is closer to how it will be used in practice.

**Why random split is not appropriate:**

- It mixes past and future data, which can lead to **data leakage**  
- The model may learn patterns from the future that wouldn’t be available in real scenarios  
- This can give overly optimistic performance results  

---

**Evaluation Metrics:**

#### 1. Mean Absolute Error (MAE)

- Measures average difference between predicted and actual items sold  

**Interpretation:**  
Easy to understand in business terms. For example, an MAE of 50 means the model is off by about 50 items on average.

---

#### 2. Root Mean Squared Error (RMSE)

- Gives higher weight to larger errors  

**Interpretation:**  
Useful when large prediction errors are costly (e.g., overestimating demand could lead to excess inventory).

---

#### 3. R² Score (R-squared)

- Shows how much variation in sales is explained by the model  

**Interpretation:**  
Helps understand overall model fit, though it should not be used alone.

---

In this business context, I would focus more on **MAE and RMSE**, as they directly relate to operational impact.

---

### B3 (b) — Explaining Model Recommendations Using Feature Importance

If the model recommends different promotions for the same store in different months, it likely means that **other features (like seasonality or customer behaviour) are influencing the decision**.

**How I would investigate:**

- Check **feature importance scores** from the model  
- Use tools like **SHAP values** to see which features influenced predictions for each month  
- Compare key inputs for December vs March (e.g., festival season, footfall, past performance)

---

**How to explain to the marketing team:**

Instead of technical terms, I would explain it like this:

- In **December**, higher demand due to holidays or festivals may make Loyalty Points more effective in encouraging repeat purchases  
- In **March**, customer behaviour may be more price-sensitive, making Flat Discounts more attractive  

The key idea is that the model is not just looking at the store, but also **time-specific factors**, which is why recommendations change.

---

### B3 (c) — Deployment and Monitoring Strategy

To make the model usable every month, a simple and reliable deployment pipeline is needed.

**1. Saving the model:**

- Save the trained model using tools like `pickle` or `joblib`  
- Store it in a central location (e.g., cloud storage or server)

---

**2. Preparing new monthly data:**

- Collect latest data (store info, promotions, calendar features)  
- Apply the same preprocessing steps used during training (encoding, scaling, feature creation)  
- Ensure the structure matches the training dataset  

---

**3. Generating recommendations:**

- For each store, simulate all promotion options  
- Predict expected items sold for each option  
- Select the promotion with the highest predicted value  

---

**4. Monitoring model performance:**

- Track prediction vs actual sales every month  
- Monitor metrics like MAE over time  

**What to watch for:**

- Sudden drop in accuracy  
- Changes in customer behaviour or market conditions  
- New patterns not captured in training data  

---

**5. Retraining strategy:**

- Retrain the model periodically (e.g., every 6–12 months)  
- Or trigger retraining when performance drops beyond a threshold  

---

This setup ensures the model remains useful over time while adapting to changes in business conditions.

---
