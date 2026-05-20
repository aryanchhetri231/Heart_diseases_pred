# **Heart Disease Prediction**



I built this project to predict whether a patient has heart disease or not using clinical data.
The idea was simple — if we can catch heart disease early, it can save lives. 

So I wanted to build something that actually works and can be used in a real setting.







## **What This Project Does**



It takes 13 clinical features of a patient (like age, blood pressure, cholesterol, etc.)
and predicts whether that person has heart disease or not. It also gives a risk level
(High, Medium, Low) and the probability score so you know how confident the model is.





## **Dataset**



* **Source**: [Heart Disease Dataset - Kaggle](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)
* **Rows**: 1025 patients
* **Columns**: 14 (13 features + 1 target)
* **Target**: 0 = No Heart Disease, 1 = Heart Disease
* **Missing Values**: None — the dataset was clean







### **Features Used**



|                                                   **Feature**|                                                   **Description**|
|-|-|
|age|Age of the patient in years|
|sex|1 = Male, 0 = Female|
|cp|Chest pain type (0 = Typical Angina, 1 = Atypical, 2 = Non-Anginal, 3 = Asymptomatic)|
|trestbps|Resting blood pressure in mm Hg|
|chol|Serum cholesterol in mg/dl|
|fbs|Fasting blood sugar > 120 mg/dl (1 = True, 0 = False)|
|restecg|Resting ECG results (0 = Normal, 1 = ST-T abnormality, 2 = LV hypertrophy)|
|thalach|Maximum heart rate achieved|
|exang|Exercise induced angina (1 = Yes, 0 = No)|
|oldpeak|ST depression induced by exercise relative to rest|
|slope|Slope of peak exercise ST segment (0 = Upsloping, 1 = Flat, 2 = Downsloping)|
|ca|Number of major vessels colored by fluoroscopy (0-4)|
|thal|Thalassemia (0 = Normal, 1 = Fixed Defect, 2 = Reversible Defect, 3 = Unknown)|







## **How I Built It**

##### 

##### **1. Exploratory Data Analysis**



* Checked data shape, types, statistics, and missing values
* Plotted boxplots for all features vs target to understand distribution
* Checked class balance — dataset was fairly balanced (512 disease, 513 no disease)

##### 

##### **2. Preprocessing**



I separated features into two groups and built a pipeline for each:

**Numerical features** → `age, trestbps, chol, thalach, oldpeak`

* Median imputation for missing values
* Standard scaling to normalize

**Categorical features** → `sex, cp, fbs, restecg, exang, slope, ca, thal`

* Most frequent imputation
* OneHot encoding

I used `ColumnTransformer + Pipeline` from scikit-learn to keep everything clean and reproducible.

##### 

##### **3. Model**



I used a **Decision Tree Classifier** as the base model and tuned it with **GridSearchCV**.



**Parameters tuned:**

|Parameter|Values Tried|
|-|-|
|criterion|gini, entropy|
|max\_depth|1, 3, 5, 7|
|min\_samples\_split|5, 10, 20|
|min\_samples\_leaf|8, 16, 32|
|max\_features|sqrt, log2|

* 5-fold cross validation
* Scoring: F1 (important for medical classification)
* Total fits: 720



**Best parameters found:**

criterion        = gini
max\_depth        = 7
max\_features     = sqrt
min\_samples\_leaf = 8
min\_samples\_split = 5




## Results

|                                                     **Metric**|                                                      **Score**|
|-|-|
|Training Accuracy|87.56%|
|Test Accuracy|82.44%|
|Precision|83.50%|
|Recall|81.90%|
|F1 Score|82.69%|





**Confusion Matrix:**
              

||                         **Predicted No**  |                           **Predicted Yes**|
|-|-|-|
|**Actual No** |83|17|
|**Actual yes**|19|86|

I focused more on **Recall and F1** than accuracy because in medical diagnosis,
missing a disease (false negative) is much worse than a false alarm (false positive).





## **API**



I deployed the model as a FastAPI endpoint for prediction.



**Run the API:**


uvicorn api:app --reload


**Open the interactive docs in browser:**


http://127.0.0.1:8000/docs


**Example input:**

json
{
  "age": 58,
  "sex": 0,
  "cp": 0,
  "trestbps": 100,
  "chol": 248,
  "fbs": 0,
  "restecg": 0,
  "thalach": 122,
  "exang": 0,
  "oldpeak": 1.0,
  "slope": 1,
  "ca": 0,
  "thal": 2
}



**Example output:**

json
{
  "prediction": 1,
  "diagnosis": "Heart Disease Detected",
  "probability\_disease": 1.0,
  "risk\_level": "High"
}




## **Project Structure**

|Heart-Disease-Prediction/<br />│<br />├── heart.csv  <br />├── heart\_diseases.ipynb  <br />├── heart\_diseases\_dt\_model.joblib  <br />├── api.py  <br />├── requirements.txt  <br />└── README.md|
|-|


       

## **What I Learned**

* Decision Trees are very interpretable and work well on medical tabular data
* GridSearchCV with proper parameter ranges helps find a model that generalizes well
* Setting `max\_depth` and `min\_samples\_leaf` is important — without limits the tree overfits badly
* Pipeline + ColumnTransformer makes the preprocessing reusable and clean
* In healthcare ML, **Recall matters more than Accuracy** because missing a sick patient is dangerous
* Always test your model with real rows from the dataset, not guessed values



\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## **Future Plans**

* Try Random Forest and XGBoost and compare with Decision Tree
* Add SHAP values for feature importance visualization
* Add more endpoints to the API (batch prediction, model info)
* Experiment with class balancing techniques like SMOTE

\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_









