# Dataset Information - xAPI-Edu-Data

## Dataset Structure

**File:** `xAPI-Edu-Data.csv`  
**Total Records:** ~480 students  
**Features:** 16 columns (15 features + 1 target)

## Column Details

### Categorical Features

1. **gender** - M (Male) / F (Female)
2. **NationalITy** - Country code (KW, USA, Jordan, Egypt, etc.)
3. **PlaceofBirth** - Birth place (usually matches nationality)
4. **StageID** - Education level:
   - lowerlevel
   - MiddleSchool
   - HighSchool
5. **GradeID** - Grade level (G-02, G-04, G-05, G-06, G-07, G-08, G-09, G-10, G-11, G-12)
6. **SectionID** - Section (A, B, C)
7. **Topic** - Subject:
   - IT
   - Math
   - English
   - Science
   - Arabic
   - Quran
8. **Semester** - F (Fall)
9. **Relation** - Parent/Guardian:
   - Father
   - Mum
10. **ParentAnsweringSurvey** - Yes / No
11. **ParentschoolSatisfaction** - Good / Bad
12. **StudentAbsenceDays** - Under-7 / Above-7

### Numeric Features

13. **raisedhands** - Number of times student raised hand (0-100)
14. **VisITedResources** - Number of times visited resources (0-90)
15. **AnnouncementsView** - Number of announcements viewed (0-55)
16. **Discussion** - Number of discussion participations (1-99)

### Target Variable

17. **Class** - Student performance level:
   - **L** (Low) - High dropout risk
   - **M** (Middle) - Moderate performance
   - **H** (High) - Good performance

## Target Mapping for Dropout Prediction

For binary dropout prediction:
- **L (Low)** → Dropout Risk = 1 (High Risk)
- **M (Middle)** → Dropout Risk = 0 (Continue)
- **H (High)** → Dropout Risk = 0 (Continue)

This mapping treats students with Low performance as at-risk for dropout.

## Feature Engineering

The code creates additional features:

1. **total_engagement** = raisedhands + VisITedResources + AnnouncementsView + Discussion
2. **avg_engagement** = Average of the 4 engagement metrics
3. **engagement_consistency** = Standard deviation of engagement metrics
4. **absence_days_numeric** = 1 if StudentAbsenceDays == "Above-7", else 0
5. **parent_satisfaction_numeric** = 1 if ParentschoolSatisfaction == "Bad", else 0
6. **parent_survey_numeric** = 1 if ParentAnsweringSurvey == "No", else 0

## Data Quality

- No missing values in the dataset
- All categorical values are consistent
- Numeric features are in reasonable ranges
- Target variable is balanced across L, M, H classes

## Usage in Model

All categorical features are label-encoded before training. The model uses:
- All 15 original features (after encoding)
- 6 engineered features
- Total: 21 features for prediction

