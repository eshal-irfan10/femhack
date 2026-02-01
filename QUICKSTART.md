# Quick Start Guide

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Download Dataset

**Option A: Manual Download (Recommended)**
1. Visit: https://www.kaggle.com/datasets/aljarah/xAPI-Edu-Data
2. Click "Download" and save the CSV file
3. Rename it to `xAPI-Edu-Data.csv` and place it in the project folder

**Option B: Using Kaggle API**
```bash
python download_data.py
```
(Requires Kaggle API setup - see download_data.py for instructions)

### Step 3: Train Model & Run App

**Train the model:**
```bash
python train_model.py
```

**Launch the Streamlit app:**
```bash
streamlit run app.py
```

The app will open automatically in your browser!

## 📋 What You'll Get

After running `train_model.py`, you'll have:
- ✅ Trained model (`model.joblib`)
- ✅ Predictions for all students (`predictions.csv`)
- ✅ Feature importance rankings (`feature_importance.csv`)

## 🎯 Using the App

1. **Upload & Predict**: Upload a CSV file with student data to get predictions
2. **View Predictions**: See top 20 high-risk students and individual details
3. **Risk Analysis**: View charts and statistics about student risk distribution

## 💡 Tips

- The model automatically detects the target column (usually "Class")
- Risk thresholds: Low (<30%), Medium (30-70%), High (>70%)
- Feature importance shows which factors contribute most to dropout risk

## ❓ Troubleshooting

**"File not found" error:**
- Make sure `xAPI-Edu-Data.csv` is in the project directory
- Check the filename matches exactly

**Model files not found in app:**
- Run `train_model.py` first to generate model files

**Import errors:**
- Make sure all dependencies are installed: `pip install -r requirements.txt`

## 📞 Need Help?

Check the main README.md for detailed documentation.

