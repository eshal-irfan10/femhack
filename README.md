# Student Dropout Early Warning System

A machine learning system that predicts which students are at risk of dropping out, enabling advisors to intervene early and provide support.

## 📋 Overview

This project implements an early warning system that:
- Predicts student dropout risk using academic and behavioral data
- Provides risk scores (Low/Medium/High) for each student
- Flags high-risk students for early intervention
- Offers explainable insights into risk factors

## 🎯 Problem Statement

Universities face challenges with student retention. This system helps identify at-risk students early in the semester so advisors can provide timely support and prevent dropouts.

## 📊 Dataset

**Dataset:** xAPI-Edu-Data  
**Source:** [Kaggle - xAPI-Edu-Data](https://www.kaggle.com/datasets/aljarah/xAPI-Edu-Data)

The dataset contains student academic and behavioral information including:
- **Demographics:** gender, NationalITy, PlaceofBirth
- **Academic Info:** StageID (lowerlevel/MiddleSchool/HighSchool), GradeID, SectionID, Topic, Semester
- **Family Info:** Relation (Father/Mum), ParentAnsweringSurvey, ParentschoolSatisfaction
- **Behavioral Data:** raisedhands, VisITedResources, AnnouncementsView, Discussion, StudentAbsenceDays
- **Target:** Class (L=Low performance/at risk, M=Middle, H=High performance)

**Note:** The Class column (L/M/H) is mapped to dropout risk where:
- **L (Low)** → High dropout risk (1)
- **M (Middle)** → Low risk, continue (0)
- **H (High)** → Low risk, continue (0)

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. Clone or download this repository

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Download the dataset:
   - Visit: https://www.kaggle.com/datasets/aljarah/xAPI-Edu-Data
   - Download the CSV file
   - Place it in the project directory as `xAPI-Edu-Data.csv`

### Training the Model

Run the training script to train the model:

```bash
python train_model.py
```

This will:
- Load and clean the data
- Perform feature engineering
- Train the model (XGBoost or Random Forest)
- Generate predictions for all students
- Save the model and preprocessing objects

**Output files:**
- `model.joblib` - Trained model
- `predictions.csv` - Predictions for all students
- `feature_importance.csv` - Feature importance rankings
- `label_encoders.joblib` - Preprocessing encoders
- `target_encoder.joblib` - Target variable encoder
- `feature_names.joblib` - Feature names used in training

### Running the Streamlit App

Launch the interactive web application:

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📁 Project Structure

```
.
├── train_model.py          # Training script
├── app.py                  # Streamlit web application
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── model.joblib           # Trained model (generated)
├── predictions.csv        # Student predictions (generated)
├── feature_importance.csv # Feature importance (generated)
└── xAPI-Edu-Data.csv     # Dataset (download required)
```

## 🔧 Data Cleaning & Preprocessing

### Steps Performed:

1. **Missing Values Handling:**
   - Numeric columns: Filled with median values
   - Categorical columns: Filled with mode values

2. **Duplicate Removal:**
   - Removed duplicate records

3. **Feature Engineering:**
   - **Engagement Features:** 
     - `total_engagement`: Sum of raisedhands, VisITedResources, AnnouncementsView, Discussion
     - `avg_engagement`: Average of engagement metrics
     - `engagement_consistency`: Standard deviation (lower = more consistent)
   - **Risk Indicators:**
     - `absence_days_numeric`: 1 if StudentAbsenceDays = "Above-7", 0 if "Under-7"
     - `parent_satisfaction_numeric`: 1 if ParentschoolSatisfaction = "Bad", 0 if "Good"
     - `parent_survey_numeric`: 1 if ParentAnsweringSurvey = "No", 0 if "Yes"

4. **Encoding:**
   - Label encoding for all categorical features (gender, NationalITy, StageID, GradeID, etc.)
   - Binary target: Class "L" → 1 (dropout risk), "M"/"H" → 0 (continue)

## 🤖 Model Selection

The system trains two models and selects the best one:

1. **XGBoost Classifier**
   - Usually provides better performance
   - Good for complex patterns
   - Parameters: n_estimators=100, max_depth=6, learning_rate=0.1

2. **Random Forest Classifier**
   - More interpretable
   - Good baseline performance
   - Parameters: n_estimators=100, max_depth=10

**Selection Criteria:** The model with higher F1 score (weighted) is selected.

## 📈 Features Used

The model uses all available features from the dataset:

**Original Features:**
- Demographics: gender, NationalITy, PlaceofBirth
- Academic: StageID, GradeID, SectionID, Topic, Semester
- Family: Relation, ParentAnsweringSurvey, ParentschoolSatisfaction
- Behavioral: raisedhands, VisITedResources, AnnouncementsView, Discussion, StudentAbsenceDays

**Engineered Features:**
- total_engagement, avg_engagement, engagement_consistency
- absence_days_numeric, parent_satisfaction_numeric, parent_survey_numeric

All categorical features are label-encoded for model compatibility.

## 🎯 Risk Thresholds

Risk levels are determined based on dropout probability:

- **Low Risk:** Risk score < 30%
- **Medium Risk:** Risk score 30% - 70%
- **High Risk:** Risk score > 70%

These thresholds can be adjusted based on institutional needs and false positive tolerance.

## 📊 Evaluation Metrics

The model is evaluated using:

- **F1 Score (Weighted):** Balances precision and recall across classes
- **AUC-ROC:** Measures model's ability to distinguish between classes
- **Classification Report:** Detailed precision, recall, and F1 for each class
- **Confusion Matrix:** Shows prediction vs. actual outcomes

## 💻 Streamlit App Features

The web application provides:

1. **Upload & Predict:**
   - Upload CSV files with student data
   - Generate risk predictions
   - Download predictions as CSV

2. **View Predictions:**
   - Top 20 high-risk students table
   - Individual student details
   - Risk score and label visualization
   - Top risk factors (feature importance)
   - Action suggestions for advisors

3. **Risk Analysis:**
   - Risk distribution charts
   - Summary statistics
   - Visual analytics

## 📤 Predictions Output Format

The `predictions.csv` file contains:

| Column | Description |
|--------|-------------|
| `student_id` | Student identifier |
| `risk_score` | Risk score (0-100) |
| `risk_label` | Risk level (Low/Medium/High) |
| `predicted_dropout` | Binary prediction (0/1) |

## 🔍 Key Reasons for Dropout Predictions

The model identifies important risk factors through feature importance analysis. Common factors include:

- Low academic performance (grades, scores)
- Poor attendance/participation
- Behavioral indicators
- Course difficulty or engagement issues

These are displayed in the Streamlit app for each student.

## ⚠️ Limitations

1. **Data Quality:** Model performance depends on data quality and completeness
2. **Temporal Aspects:** Current version doesn't explicitly model temporal sequences
3. **External Factors:** May not capture external factors (financial, personal) not in data
4. **Generalization:** Model trained on specific dataset may need retraining for different institutions
5. **Early Detection:** Uses available early-semester features, but may miss very early indicators

## 🎓 Use Cases

- **Academic Advisors:** Identify students needing immediate support
- **Student Success Teams:** Prioritize intervention efforts
- **Administration:** Monitor overall retention risk
- **Faculty:** Understand factors affecting student success

## 🔮 Future Improvements

- Real-time data integration
- Temporal modeling (LSTM/Time Series)
- Fairness and bias analysis
- Automated intervention recommendations
- Integration with student information systems

## 📝 License

This project is provided as-is for educational and research purposes.

## 👥 Credits

- Dataset: [xAPI-Edu-Data on Kaggle](https://www.kaggle.com/datasets/aljarah/xAPI-Edu-Data)
- Built with: Python, scikit-learn, XGBoost, Streamlit

## 📧 Support

For questions or issues, please refer to the code comments or create an issue in the repository.

---

**Note:** This system is designed to assist advisors, not replace human judgment. All predictions should be reviewed by qualified staff before taking action.

