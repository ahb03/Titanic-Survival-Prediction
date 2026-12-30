
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# -----------------------------------
# 1. PAGE SETTINGS
# -----------------------------------

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="wide"
)

st.title("🚢 Titanic Survival Prediction")
st.write(
    "Exploratory Data Analysis and Machine Learning "
    "using the Titanic Dataset."
)

# -----------------------------------
# 2. LOAD DATASET
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent

@st.cache_data
def load_data():
    data = pd.read_csv(BASE_DIR / "titanic.csv")
    return data

df = load_data()

# Keep original data for EDA and ML
eda_df = df.copy()
raw_df = df.copy()

# -----------------------------------
# 3. DATASET OVERVIEW
# -----------------------------------

st.header("1. Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Rows", df.shape[0])

with col2:
    st.metric("Total Columns", df.shape[1])

with col3:
    st.metric("Duplicate Rows", df.duplicated().sum())

st.subheader("First Five Rows")
st.dataframe(df.head())

st.subheader("Dataset Information")

info_df = pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str).values,
    "Missing Values": df.isnull().sum().values
})

st.dataframe(info_df)

st.subheader("Statistical Summary")
st.dataframe(df.describe())

# -----------------------------------
# 4. TARGET VARIABLE
# -----------------------------------

st.header("2. Target Variable Analysis")

survival_counts = df["Survived"].value_counts()

col1, col2 = st.columns(2)

with col1:
    st.metric("Did Not Survive", int(survival_counts.get(0, 0)))

with col2:
    st.metric("Survived", int(survival_counts.get(1, 0)))

fig, ax = plt.subplots()
sns.countplot(data=df, x="Survived", ax=ax)
ax.set_title("Survival Distribution")
ax.set_xlabel("Survived (0 = No, 1 = Yes)")
ax.set_ylabel("Number of Passengers")
st.pyplot(fig)
plt.close(fig)

# -----------------------------------
# 5. MISSING VALUES
# -----------------------------------

st.header("3. Missing Values Analysis")

missing_values = df.isnull().sum()

missing_df = pd.DataFrame({
    "Column": missing_values.index,
    "Missing Values": missing_values.values
})

st.dataframe(missing_df)

# -----------------------------------
# 6. DATA PREPROCESSING
# -----------------------------------

st.header("4. Data Preprocessing")

st.write("Preprocessing decisions:")

st.write("""
- Duplicate rows are removed.
- Missing Age values are filled using the median.
- Missing Embarked values are filled using the most frequent value.
- Cabin is removed because it contains many missing values.
- Sex and Embarked are converted into numerical values through One-Hot Encoding in the ML pipeline.
- Numerical features are scaled using StandardScaler.
""")

# -----------------------------------
# 7. EXPLORATORY DATA ANALYSIS
# -----------------------------------

st.header("5. Exploratory Data Analysis")

# Graph 1: Age Distribution

st.subheader("Graph 1: Age Distribution")

fig, ax = plt.subplots()
sns.histplot(data=eda_df, x="Age", bins=30, kde=True, ax=ax)
ax.set_title("Age Distribution")
ax.set_xlabel("Age")
ax.set_ylabel("Frequency")
st.pyplot(fig)
plt.close(fig)

st.write(
    "Explanation: The graph shows the age distribution "
    "of Titanic passengers. Many passengers were young adults."
)

# Graph 2: Fare Distribution

st.subheader("Graph 2: Fare Distribution")

fig, ax = plt.subplots()
sns.histplot(data=eda_df, x="Fare", bins=30, kde=True, ax=ax)
ax.set_title("Fare Distribution")
ax.set_xlabel("Fare")
ax.set_ylabel("Frequency")
st.pyplot(fig)
plt.close(fig)

st.write(
    "Explanation: Most passengers paid lower fares, "
    "while a small number paid much higher fares."
)

# Graph 3: Survival by Gender

st.subheader("Graph 3: Survival Rate by Gender")

fig, ax = plt.subplots()
sns.barplot(
    data=eda_df,
    x="Sex",
    y="Survived",
    errorbar=None,
    ax=ax
)
ax.set_title("Survival Rate by Gender")
ax.set_ylabel("Survival Rate")
st.pyplot(fig)
plt.close(fig)

st.write(
    "Explanation: Female passengers had a higher survival "
    "rate than male passengers."
)

# Graph 4: Survival by Passenger Class

st.subheader("Graph 4: Survival Rate by Passenger Class")

fig, ax = plt.subplots()
sns.barplot(
    data=eda_df,
    x="Pclass",
    y="Survived",
    errorbar=None,
    ax=ax
)
ax.set_title("Survival Rate by Passenger Class")
ax.set_xlabel("Passenger Class")
ax.set_ylabel("Survival Rate")
st.pyplot(fig)
plt.close(fig)

st.write(
    "Explanation: First-class passengers had a higher survival "
    "rate than passengers in second and third class."
)

# Graph 5: Gender and Survival Count

st.subheader("Graph 5: Gender vs Survival Count")

fig, ax = plt.subplots()
sns.countplot(
    data=eda_df,
    x="Sex",
    hue="Survived",
    ax=ax
)
ax.set_title("Gender vs Survival Count")
ax.set_xlabel("Gender")
ax.set_ylabel("Number of Passengers")
st.pyplot(fig)
plt.close(fig)

# Graph 6: Correlation Heatmap

st.subheader("Graph 6: Correlation Heatmap")

numeric_data = eda_df[
    ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
]

fig, ax = plt.subplots(figsize=(9, 5))
sns.heatmap(
    numeric_data.corr(),
    annot=True,
    cmap="coolwarm",
    ax=ax
)
ax.set_title("Correlation Heatmap")
st.pyplot(fig)
plt.close(fig)

st.write(
    "Explanation: The heatmap shows relationships between "
    "numerical variables. Pclass has a negative correlation "
    "with survival, while Fare has a positive correlation."
)

# -----------------------------------
# 8. MACHINE LEARNING
# -----------------------------------

st.header("6. Machine Learning Model")

# Remove duplicate rows for model training
raw_df = raw_df.drop_duplicates()

# Select input features
features = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked"
]

X = raw_df[features]
y = raw_df["Survived"]

# Numerical and categorical columns
numerical_features = [
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare"
]

categorical_features = [
    "Sex",
    "Embarked"
]

# Numerical preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# Feature selection
feature_selector = SelectFromModel(
    RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),
    threshold="median"
)

# Complete machine learning pipeline
model = Pipeline([
    ("preprocessing", preprocessor),
    ("feature_selection", feature_selector),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

st.success("Random Forest model trained successfully!")

# -----------------------------------
# 9. MODEL EVALUATION
# -----------------------------------

st.header("7. Model Evaluation")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Accuracy", f"{accuracy:.2%}")

with col2:
    st.metric("Precision", f"{precision:.2%}")

with col3:
    st.metric("Recall", f"{recall:.2%}")

with col4:
    st.metric("F1 Score", f"{f1:.2%}")

# Confusion Matrix
st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Survived", "Survived"],
    yticklabels=["Not Survived", "Survived"],
    ax=ax
)

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix")

st.pyplot(fig)
plt.close(fig)

# Classification Report
st.subheader("Classification Report")

report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

st.dataframe(pd.DataFrame(report).transpose())

# -----------------------------------
# 10. SELECTED FEATURES
# -----------------------------------

st.header("8. Feature Selection")

feature_names = model.named_steps[
    "preprocessing"
].get_feature_names_out()

selected_mask = model.named_steps[
    "feature_selection"
].get_support()

selected_features = feature_names[selected_mask]

st.write("Selected Features:")
st.write(list(selected_features))

# -----------------------------------
# 11. INTERACTIVE SURVIVAL PREDICTION
# -----------------------------------

st.header("9. Predict Passenger Survival")

st.write("Enter passenger information to predict survival.")

with st.form("prediction_form"):

    passenger_class = st.selectbox(
        "Passenger Class",
        [1, 2, 3]
    )

    sex = st.selectbox(
        "Gender",
        ["male", "female"]
    )

    age = st.number_input(
        "Age",
        min_value=0.0,
        max_value=100.0,
        value=25.0
    )

    siblings = st.number_input(
        "Number of Siblings/Spouses",
        min_value=0,
        max_value=10,
        value=0
    )

    parents = st.number_input(
        "Number of Parents/Children",
        min_value=0,
        max_value=10,
        value=0
    )

    fare = st.number_input(
        "Ticket Fare",
        min_value=0.0,
        value=20.0
    )

    embarked = st.selectbox(
        "Embarked Port",
        ["S", "C", "Q"]
    )

    submit = st.form_submit_button("Predict Survival")

if submit:

    passenger_data = pd.DataFrame({
        "Pclass": [passenger_class],
        "Sex": [sex],
        "Age": [age],
        "SibSp": [siblings],
        "Parch": [parents],
        "Fare": [fare],
        "Embarked": [embarked]
    })

    prediction = model.predict(passenger_data)

    if prediction[0] == 1:
        st.success("Prediction: Passenger is likely to survive.")
    else:
        st.error("Prediction: Passenger is unlikely to survive.")

# -----------------------------------
# 12. FOOTER
# -----------------------------------

st.divider()

st.write(
    "Titanic Survival Prediction Project | "
    "Data Science | Python and Streamlit"
)
