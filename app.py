"""
Student Dropout Early Warning System - Streamlit App
This app allows advisors to upload student data and view dropout risk predictions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Student Dropout Early Warning System",
    page_icon="🎓",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .risk-high {
        background-color: #ff6b6b;
        color: white;
        padding: 0.5rem;
        border-radius: 0.5rem;
        font-weight: bold;
    }
    .risk-medium {
        background-color: #ffd93d;
        color: black;
        padding: 0.5rem;
        border-radius: 0.5rem;
        font-weight: bold;
    }
    .risk-low {
        background-color: #6bcf7f;
        color: white;
        padding: 0.5rem;
        border-radius: 0.5rem;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_model():
    """Load the trained model and preprocessing objects."""
    try:
        model = joblib.load('model.joblib')
        label_encoders = joblib.load('label_encoders.joblib')
        target_encoder = joblib.load('target_encoder.joblib')
        feature_names = joblib.load('feature_names.joblib')
        return model, label_encoders, target_encoder, feature_names
    except FileNotFoundError:
        return None, None, None, None

def preprocess_data(df, label_encoders, feature_names):
    """Preprocess uploaded data using saved encoders."""
    df_processed = df.copy()
    
    # Remove target column if present
    if 'Class' in df_processed.columns:
        df_processed = df_processed.drop(columns=['Class'])
    
    # Create risk features (same as training)
    activity_cols = ['raisedhands', 'VisITedResources', 'AnnouncementsView', 'Discussion']
    available_activity_cols = [col for col in activity_cols if col in df_processed.columns]
    
    if available_activity_cols:
        df_processed['total_engagement'] = df_processed[available_activity_cols].sum(axis=1)
        df_processed['avg_engagement'] = df_processed[available_activity_cols].mean(axis=1)
        df_processed['engagement_consistency'] = df_processed[available_activity_cols].std(axis=1)
    
    if 'StudentAbsenceDays' in df_processed.columns:
        df_processed['absence_days_numeric'] = (df_processed['StudentAbsenceDays'] == 'Above-7').astype(int)
    
    if 'ParentschoolSatisfaction' in df_processed.columns:
        df_processed['parent_satisfaction_numeric'] = (df_processed['ParentschoolSatisfaction'] == 'Bad').astype(int)
    
    if 'ParentAnsweringSurvey' in df_processed.columns:
        df_processed['parent_survey_numeric'] = (df_processed['ParentAnsweringSurvey'] == 'No').astype(int)
    
    # Encode categorical features
    for col in df_processed.columns:
        if col in label_encoders:
            le = label_encoders[col]
            # Handle unseen categories
            df_processed[col] = df_processed[col].astype(str)
            unique_values = df_processed[col].unique()
            for val in unique_values:
                if val not in le.classes_:
                    # Use most common class for unseen values
                    df_processed[col] = df_processed[col].replace(val, le.classes_[0])
            df_processed[col] = le.transform(df_processed[col])
    
    # Ensure all required features are present
    for feature in feature_names:
        if feature not in df_processed.columns:
            df_processed[feature] = 0
    
    # Select only the features used in training
    df_processed = df_processed[feature_names]
    
    return df_processed

def get_risk_color(risk_label):
    """Get color class for risk label."""
    if risk_label == 'High':
        return 'risk-high'
    elif risk_label == 'Medium':
        return 'risk-medium'
    else:
        return 'risk-low'

def get_action_suggestions(risk_label, risk_score, top_features):
    """Generate action suggestions based on risk level."""
    suggestions = []
    
    if risk_label == 'High':
        suggestions.append("🚨 **Immediate Action Required**")
        suggestions.append("• Schedule urgent meeting with student")
        suggestions.append("• Contact student's family/guardian")
        suggestions.append("• Assign dedicated advisor for support")
        suggestions.append("• Review academic performance and attendance")
    elif risk_label == 'Medium':
        suggestions.append("⚠️ **Monitor Closely**")
        suggestions.append("• Schedule check-in meeting")
        suggestions.append("• Review academic progress")
        suggestions.append("• Provide additional resources if needed")
    else:
        suggestions.append("✅ **Low Risk - Continue Monitoring**")
        suggestions.append("• Regular check-ins as scheduled")
        suggestions.append("• Maintain current support level")
    
    # Add feature-specific suggestions
    if top_features is not None and len(top_features) > 0:
        top_feature = top_features.iloc[0]['feature']
        suggestions.append(f"\n**Key Concern:** {top_feature}")
        suggestions.append("• Focus intervention on this area")
    
    return "\n".join(suggestions)

def main():
    """Main Streamlit app."""
    st.markdown('<div class="main-header">🎓 Student Dropout Early Warning System</div>', unsafe_allow_html=True)
    
    # Load model
    model, label_encoders, target_encoder, feature_names = load_model()
    
    if model is None:
        st.error("⚠️ Model files not found! Please run 'train_model.py' first to train the model.")
        st.info("""
        **To get started:**
        1. Download the dataset from: https://www.kaggle.com/datasets/aljarah/xAPI-Edu-Data
        2. Place the CSV file in the project directory
        3. Run: `python train_model.py`
        4. Refresh this app
        """)
        return
    
    # Sidebar
    st.sidebar.header("📊 Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["Upload & Predict", "View Predictions", "Risk Analysis"]
    )
    
    # Load existing predictions if available
    try:
        existing_predictions = pd.read_csv('predictions.csv')
    except FileNotFoundError:
        existing_predictions = None
    
    if page == "Upload & Predict":
        st.header("📤 Upload Student Data")
        
        uploaded_file = st.file_uploader(
            "Upload a CSV file with student data",
            type=['csv'],
            help="The CSV should have the same columns as the training data"
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"✅ Successfully loaded {len(df)} student records")
                
                # Display data preview
                with st.expander("📋 Preview Data"):
                    st.dataframe(df.head(10))
                
                # Preprocess and predict
                if st.button("🔮 Generate Risk Predictions", type="primary"):
                    with st.spinner("Processing data and generating predictions..."):
                        try:
                            # Preprocess
                            df_processed = preprocess_data(df, label_encoders, feature_names)
                            
                            # Predict
                            predictions = model.predict(df_processed)
                            probabilities = model.predict_proba(df_processed)[:, 1]
                            risk_scores = probabilities * 100
                            
                            # Create risk labels
                            risk_labels = []
                            for score in risk_scores:
                                if score < 30:
                                    risk_labels.append('Low')
                                elif score < 70:
                                    risk_labels.append('Medium')
                                else:
                                    risk_labels.append('High')
                            
                            # Create student IDs
                            if 'student_id' in df.columns:
                                student_ids = df['student_id'].values
                            else:
                                # Use index + 1 for readable IDs
                                student_ids = df.index + 1
                            
                            # Create results dataframe
                            results_df = pd.DataFrame({
                                'student_id': student_ids,
                                'risk_score': risk_scores.round(2),
                                'risk_label': risk_labels,
                                'predicted_dropout': predictions
                            })
                            
                            # Store in session state
                            st.session_state['predictions'] = results_df
                            st.session_state['original_data'] = df
                            
                            st.success("✅ Predictions generated successfully!")
                            
                            # Show summary
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Total Students", len(results_df))
                            with col2:
                                high_risk = len(results_df[results_df['risk_label'] == 'High'])
                                st.metric("High Risk", high_risk, delta=f"{high_risk/len(results_df)*100:.1f}%")
                            with col3:
                                medium_risk = len(results_df[results_df['risk_label'] == 'Medium'])
                                st.metric("Medium Risk", medium_risk)
                            with col4:
                                low_risk = len(results_df[results_df['risk_label'] == 'Low'])
                                st.metric("Low Risk", low_risk)
                            
                            # Download button
                            csv = results_df.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Predictions CSV",
                                data=csv,
                                file_name="student_risk_predictions.csv",
                                mime="text/csv"
                            )
                            
                        except Exception as e:
                            st.error(f"❌ Error during prediction: {str(e)}")
                            st.info("Please ensure your CSV file has the same structure as the training data.")
            
            except Exception as e:
                st.error(f"❌ Error loading file: {str(e)}")
    
    elif page == "View Predictions":
        st.header("👥 High-Risk Students Dashboard")
        
        # Check for predictions
        if 'predictions' in st.session_state:
            predictions_df = st.session_state['predictions']
        elif existing_predictions is not None:
            predictions_df = existing_predictions
            st.info("📊 Showing predictions from saved file. Upload new data to generate fresh predictions.")
        else:
            st.warning("⚠️ No predictions available. Please upload data and generate predictions first.")
            return
        
        # Filter options
        col1, col2 = st.columns(2)
        with col1:
            risk_filter = st.selectbox(
                "Filter by Risk Level",
                ["All", "High", "Medium", "Low"]
            )
        with col2:
            sort_by = st.selectbox(
                "Sort by",
                ["Risk Score (High to Low)", "Risk Score (Low to High)", "Student ID"]
            )
        
        # Filter and sort
        if risk_filter != "All":
            filtered_df = predictions_df[predictions_df['risk_label'] == risk_filter].copy()
        else:
            filtered_df = predictions_df.copy()
        
        if sort_by == "Risk Score (High to Low)":
            filtered_df = filtered_df.sort_values('risk_score', ascending=False)
        elif sort_by == "Risk Score (Low to High)":
            filtered_df = filtered_df.sort_values('risk_score', ascending=True)
        else:
            filtered_df = filtered_df.sort_values('student_id')
        
        # Show top 20 high-risk students
        st.subheader("🔴 Top 20 High-Risk Students")
        top_20 = filtered_df.head(20)
        
        # Display table with styling
        display_df = top_20[['student_id', 'risk_score', 'risk_label', 'predicted_dropout']].copy()
        st.dataframe(display_df, use_container_width=True, height=400)
        
        # Student details section
        st.subheader("🔍 Student Details")
        student_ids = filtered_df['student_id'].tolist()
        selected_student = st.selectbox("Select a student to view details", student_ids)
        
        if selected_student:
            student_data = filtered_df[filtered_df['student_id'] == selected_student].iloc[0]
            
            col1, col2, col3 = st.columns(3)
            with col1:
                risk_score = student_data['risk_score']
                st.metric("Risk Score", f"{risk_score:.2f}%")
            with col2:
                risk_label = student_data['risk_label']
                risk_class = get_risk_color(risk_label)
                st.markdown(f'<div class="{risk_class}">Risk Level: {risk_label}</div>', unsafe_allow_html=True)
            with col3:
                dropout_pred = "Yes" if student_data['predicted_dropout'] == 1 else "No"
                st.metric("Predicted Dropout", dropout_pred)
            
            # Feature importance (if available)
            try:
                feature_importance = pd.read_csv('feature_importance.csv')
                top_features = feature_importance.head(5)
                
                st.subheader("📊 Top Risk Factors")
                fig = px.bar(
                    top_features,
                    x='importance',
                    y='feature',
                    orientation='h',
                    title="Top 5 Contributing Factors",
                    labels={'importance': 'Importance', 'feature': 'Feature'}
                )
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
                
                # Action suggestions
                st.subheader("💡 Recommended Actions")
                suggestions = get_action_suggestions(risk_label, risk_score, top_features)
                st.markdown(suggestions)
                
            except FileNotFoundError:
                st.info("Feature importance data not available.")
    
    elif page == "Risk Analysis":
        st.header("📈 Risk Analysis Dashboard")
        
        # Check for predictions
        if 'predictions' in st.session_state:
            predictions_df = st.session_state['predictions']
        elif existing_predictions is not None:
            predictions_df = existing_predictions
        else:
            st.warning("⚠️ No predictions available. Please upload data and generate predictions first.")
            return
        
        # Risk distribution
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Risk Level Distribution")
            risk_counts = predictions_df['risk_label'].value_counts()
            fig_pie = px.pie(
                values=risk_counts.values,
                names=risk_counts.index,
                title="Students by Risk Level",
                color_discrete_map={'High': '#ff6b6b', 'Medium': '#ffd93d', 'Low': '#6bcf7f'}
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            st.subheader("Risk Score Distribution")
            fig_hist = px.histogram(
                predictions_df,
                x='risk_score',
                nbins=30,
                title="Distribution of Risk Scores",
                labels={'risk_score': 'Risk Score (%)', 'count': 'Number of Students'}
            )
            fig_hist.update_layout(showlegend=False)
            st.plotly_chart(fig_hist, use_container_width=True)
        
        # Statistics
        st.subheader("📊 Summary Statistics")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Students", len(predictions_df))
        with col2:
            avg_risk = predictions_df['risk_score'].mean()
            st.metric("Average Risk Score", f"{avg_risk:.2f}%")
        with col3:
            high_risk_pct = len(predictions_df[predictions_df['risk_label'] == 'High']) / len(predictions_df) * 100
            st.metric("High Risk %", f"{high_risk_pct:.1f}%")
        with col4:
            predicted_dropouts = predictions_df['predicted_dropout'].sum()
            st.metric("Predicted Dropouts", predicted_dropouts)

if __name__ == "__main__":
    main()

