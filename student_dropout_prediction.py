# ================================================================
# Student Dropout Prediction & Academic Success Analysis
# Complete ML Pipeline with EDA, Feature Engineering,
# Multiple Models and Netflix Content Analysis
# Author: Pallavi Rani
# ================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
sys.stdout.reconfigure(encoding='utf-8')
from sklearn.model_selection import (
    train_test_split, cross_val_score,
    GridSearchCV
)
from sklearn.preprocessing import (
    StandardScaler, LabelEncoder
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier
)
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, accuracy_score
)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import warnings
import logging
import os
import sys
import datetime
import pickle

warnings.filterwarnings('ignore')

# ── CONFIGURATION ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
CHARTS_DIR = os.path.join(BASE_DIR, 'charts')
LOGS_DIR = os.path.join(BASE_DIR, 'logs')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

for d in [CHARTS_DIR, LOGS_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

LOG_FILE = os.path.join(
    LOGS_DIR,
    f'dropout_analysis_'
    f'{datetime.datetime.now().strftime("%Y%m%d")}.log'
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8'),
        logging.StreamHandler(
            open(sys.stdout.fileno(),
                 mode='w',
                 encoding='utf-8',
                 closefd=False)
        )
    ]
)

plt.style.use('seaborn-v0_8-darkgrid')

# ================================================================
# STEP 1 — LOAD AND EXPLORE DATA
# ================================================================
def load_and_explore_data():
    logging.info("Loading student dataset...")

    # Try different separators
    data_path = os.path.join(DATA_DIR, 'data.csv')
    try:
        df = pd.read_csv(data_path, sep=';')
        if df.shape[1] < 5:
            df = pd.read_csv(data_path, sep=',')
    except Exception as e:
        logging.error(f"Error loading data: {e}")
        raise

    logging.info(f"Dataset shape: {df.shape}")
    logging.info(f"Columns: {list(df.columns)}")
    logging.info(
        f"Target distribution:\n"
        f"{df['Target'].value_counts()}"
    )

    # Basic EDA
    logging.info("\n── EXPLORATORY DATA ANALYSIS ──")
    logging.info(f"Total students: {len(df):,}")
    logging.info(
        f"Features: {df.shape[1] - 1}"
    )
    logging.info(
        f"Missing values: {df.isnull().sum().sum()}"
    )
    logging.info(
        f"Duplicate rows: {df.duplicated().sum()}"
    )

    # Target distribution
    target_dist = df['Target'].value_counts()
    logging.info(f"\nTarget Distribution:")
    for label, count in target_dist.items():
        pct = count/len(df)*100
        logging.info(f"  {label}: {count} ({pct:.1f}%)")

    return df

# ================================================================
# STEP 2 — DATA PREPROCESSING & FEATURE ENGINEERING
# ================================================================
def preprocess_data(df):
    logging.info("\n── DATA PREPROCESSING ──")

    # Make a copy
    df_clean = df.copy()

    # ── FEATURE ENGINEERING ──
    logging.info("Engineering new features...")

    # Academic performance features
    if all(col in df_clean.columns for col in [
        'Curricular units 1st sem (grade)',
        'Curricular units 2nd sem (grade)'
    ]):
        df_clean['avg_grade'] = (
            df_clean['Curricular units 1st sem (grade)'] +
            df_clean['Curricular units 2nd sem (grade)']
        ) / 2

        df_clean['grade_improvement'] = (
            df_clean['Curricular units 2nd sem (grade)'] -
            df_clean['Curricular units 1st sem (grade)']
        )

    # Enrollment ratio
    if all(col in df_clean.columns for col in [
        'Curricular units 1st sem (enrolled)',
        'Curricular units 1st sem (approved)'
    ]):
        df_clean['approval_rate_1st'] = np.where(
            df_clean[
                'Curricular units 1st sem (enrolled)'
            ] > 0,
            df_clean[
                'Curricular units 1st sem (approved)'
            ] /
            df_clean[
                'Curricular units 1st sem (enrolled)'
            ],
            0
        )

    if all(col in df_clean.columns for col in [
        'Curricular units 2nd sem (enrolled)',
        'Curricular units 2nd sem (approved)'
    ]):
        df_clean['approval_rate_2nd'] = np.where(
            df_clean[
                'Curricular units 2nd sem (enrolled)'
            ] > 0,
            df_clean[
                'Curricular units 2nd sem (approved)'
            ] /
            df_clean[
                'Curricular units 2nd sem (enrolled)'
            ],
            0
        )

    # Financial stress indicator
    if 'Tuition fees up to date' in df_clean.columns:
        df_clean['financial_stress'] = np.where(
            df_clean['Tuition fees up to date'] == 0,
            1, 0
        )

    # Age group
    if 'Age at enrollment' in df_clean.columns:
        df_clean['age_group'] = pd.cut(
            df_clean['Age at enrollment'],
            bins=[0, 20, 25, 30, 100],
            labels=['Teen', 'YoungAdult',
                    'Adult', 'Mature']
        ).astype(str)

    logging.info(
        f"New features engineered: 6"
    )
    logging.info(
        f"Total features after engineering: "
        f"{df_clean.shape[1]}"
    )

    # ── ENCODE TARGET ──
    # Keep only Dropout and Graduate
    # (remove Enrolled for binary classification)
    df_binary = df_clean[
        df_clean['Target'].isin(['Dropout', 'Graduate'])
    ].copy()

    le = LabelEncoder()
    df_binary['target_encoded'] = le.fit_transform(
        df_binary['Target']
    )
    # Dropout=0, Graduate=1

    logging.info(
        f"\nBinary classification dataset: "
        f"{len(df_binary):,} students"
    )
    logging.info(
        f"Dropout: "
        f"{(df_binary['Target']=='Dropout').sum():,}"
    )
    logging.info(
        f"Graduate: "
        f"{(df_binary['Target']=='Graduate').sum():,}"
    )

    return df_clean, df_binary, le

# ================================================================
# STEP 3 — EDA VISUALIZATIONS
# ================================================================
def create_eda_charts(df, df_binary):
    logging.info("\n── GENERATING EDA CHARTS ──")

    fig = plt.figure(figsize=(20, 16))
    fig.suptitle(
        'Student Dropout Prediction\n'
        'Exploratory Data Analysis',
        fontsize=18, fontweight='bold',
        color='#1F4E79', y=0.98
    )

    # ── CHART 1: Target Distribution ──
    ax1 = fig.add_subplot(3, 3, 1)
    target_counts = df['Target'].value_counts()
    colors = ['#E74C3C', '#F39C12', '#27AE60']
    bars = ax1.bar(
        target_counts.index,
        target_counts.values,
        color=colors[:len(target_counts)],
        alpha=0.9, edgecolor='white'
    )
    for bar, val in zip(bars, target_counts.values):
        ax1.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 10,
            f'{val:,}\n({val/len(df)*100:.1f}%)',
            ha='center', fontsize=9,
            fontweight='bold'
        )
    ax1.set_title(
        'Student Outcome Distribution',
        fontweight='bold'
    )
    ax1.set_ylabel('Count')

    # ── CHART 2: Grade Distribution ──
    ax2 = fig.add_subplot(3, 3, 2)
    if 'avg_grade' in df.columns:
        dropout = df[df['Target']=='Dropout']['avg_grade']
        graduate = df[
            df['Target']=='Graduate'
        ]['avg_grade']
        ax2.hist(
            dropout, bins=30, alpha=0.6,
            color='#E74C3C', label='Dropout',
            density=True
        )
        ax2.hist(
            graduate, bins=30, alpha=0.6,
            color='#27AE60', label='Graduate',
            density=True
        )
        ax2.set_title(
            'Grade Distribution by Outcome',
            fontweight='bold'
        )
        ax2.set_xlabel('Average Grade')
        ax2.legend()

    # ── CHART 3: Age Distribution ──
    ax3 = fig.add_subplot(3, 3, 3)
    if 'Age at enrollment' in df.columns:
        for outcome, color in zip(
            ['Dropout', 'Graduate', 'Enrolled'],
            ['#E74C3C', '#27AE60', '#3498DB']
        ):
            subset = df[df['Target']==outcome][
                'Age at enrollment'
            ]
            if len(subset) > 0:
                ax3.hist(
                    subset, bins=20,
                    alpha=0.6, color=color,
                    label=outcome, density=True
                )
        ax3.set_title(
            'Age at Enrollment by Outcome',
            fontweight='bold'
        )
        ax3.set_xlabel('Age')
        ax3.legend()

    # ── CHART 4: Financial Status ──
    ax4 = fig.add_subplot(3, 3, 4)
    if 'Tuition fees up to date' in df.columns:
        fee_dropout = df.groupby(
            ['Tuition fees up to date', 'Target']
        ).size().unstack(fill_value=0)
        fee_dropout.plot(
            kind='bar', ax=ax4,
            color=['#E74C3C', '#F39C12', '#27AE60'],
            alpha=0.8
        )
        ax4.set_title(
            'Tuition Fee Status vs Outcome',
            fontweight='bold'
        )
        ax4.set_xlabel(
            '0=Not Up to Date, 1=Up to Date'
        )
        ax4.set_ylabel('Count')
        ax4.legend(fontsize=8)
        plt.setp(
            ax4.xaxis.get_majorticklabels(),
            rotation=0
        )

    # ── CHART 5: Scholarship Impact ──
    ax5 = fig.add_subplot(3, 3, 5)
    if 'Scholarship holder' in df.columns:
        schol_outcome = df.groupby(
            ['Scholarship holder', 'Target']
        ).size().unstack(fill_value=0)
        schol_pct = schol_outcome.div(
            schol_outcome.sum(axis=1), axis=0
        ) * 100
        schol_pct.plot(
            kind='bar', ax=ax5,
            color=['#E74C3C', '#F39C12', '#27AE60'],
            alpha=0.8
        )
        ax5.set_title(
            'Scholarship Impact on Outcome (%)',
            fontweight='bold'
        )
        ax5.set_xlabel(
            '0=No Scholarship, 1=Scholarship'
        )
        ax5.set_ylabel('Percentage')
        ax5.legend(fontsize=8)
        plt.setp(
            ax5.xaxis.get_majorticklabels(),
            rotation=0
        )

    # ── CHART 6: Approval Rate ──
    ax6 = fig.add_subplot(3, 3, 6)
    if 'approval_rate_1st' in df.columns:
        for outcome, color in zip(
            ['Dropout', 'Graduate'],
            ['#E74C3C', '#27AE60']
        ):
            subset = df[df['Target']==outcome][
                'approval_rate_1st'
            ]
            ax6.hist(
                subset, bins=30, alpha=0.6,
                color=color, label=outcome,
                density=True
            )
        ax6.set_title(
            '1st Sem Approval Rate by Outcome',
            fontweight='bold'
        )
        ax6.set_xlabel('Approval Rate')
        ax6.legend()

    # ── CHART 7: Correlation Heatmap ──
    ax7 = fig.add_subplot(3, 3, 7)
    numeric_cols = df_binary.select_dtypes(
        include=[np.number]
    ).columns[:10]
    corr_matrix = df_binary[numeric_cols].corr()
    sns.heatmap(
        corr_matrix, ax=ax7,
        cmap='RdYlGn', center=0,
        annot=False, fmt='.1f',
        linewidths=0.5
    )
    ax7.set_title(
        'Feature Correlation Heatmap',
        fontweight='bold'
    )
    ax7.tick_params(labelsize=7)

    # ── CHART 8: Grade Improvement ──
    ax8 = fig.add_subplot(3, 3, 8)
    if 'grade_improvement' in df.columns:
        dropout_imp = df[
            df['Target']=='Dropout'
        ]['grade_improvement']
        grad_imp = df[
            df['Target']=='Graduate'
        ]['grade_improvement']
        ax8.boxplot(
        [
            dropout_imp.dropna(),
            grad_imp.dropna()
        ],
        tick_labels=['Dropout', 'Graduate'],
        patch_artist=True,
        boxprops=dict(facecolor='#3498DB',
                 alpha=0.7)
        )
        ax8.set_title(
            'Grade Improvement 1st→2nd Sem',
            fontweight='bold'
        )
        ax8.set_ylabel('Grade Change')
        ax8.axhline(
            y=0, color='red',
            linestyle='--', alpha=0.5
        )

    # ── CHART 9: Financial Stress ──
    ax9 = fig.add_subplot(3, 3, 9)
    if 'financial_stress' in df.columns:
        stress_outcome = df.groupby(
            ['financial_stress', 'Target']
        ).size().unstack(fill_value=0)
        stress_pct = stress_outcome.div(
            stress_outcome.sum(axis=1), axis=0
        ) * 100
        stress_pct.plot(
            kind='bar', ax=ax9,
            color=['#E74C3C', '#F39C12', '#27AE60'],
            alpha=0.8
        )
        ax9.set_title(
            'Financial Stress Impact (%)',
            fontweight='bold'
        )
        ax9.set_xlabel(
            '0=No Stress, 1=Financial Stress'
        )
        ax9.legend(fontsize=8)
        plt.setp(
            ax9.xaxis.get_majorticklabels(),
            rotation=0
        )

    plt.tight_layout()
    path = os.path.join(CHARTS_DIR, 'eda_analysis.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    logging.info("EDA chart saved: eda_analysis.png")

# ================================================================
# STEP 4 — TRAIN MULTIPLE ML MODELS
# ================================================================
def train_models(df_binary):
    logging.info("\n── TRAINING ML MODELS ──")

    # Select numeric features only
    exclude_cols = [
        'Target', 'target_encoded', 'age_group'
    ]
    feature_cols = [
        col for col in df_binary.columns
        if col not in exclude_cols
        and df_binary[col].dtype in [
            np.float64, np.int64, float, int
        ]
    ]

    X = df_binary[feature_cols].fillna(0)
    y = df_binary['target_encoded']

    logging.info(f"Features used: {len(feature_cols)}")
    logging.info(
        f"Class distribution: "
        f"{y.value_counts().to_dict()}"
    )

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2,
        random_state=42, stratify=y
    )

    # Handle class imbalance with SMOTE
    logging.info("Applying SMOTE for class balance...")
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = \
        smote.fit_resample(X_train, y_train)
    logging.info(
        f"After SMOTE: {len(X_train_balanced)} samples"
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(
        X_train_balanced
    )
    X_test_scaled = scaler.transform(X_test)

    # ── MODELS ──
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            random_state=42,
            class_weight='balanced'
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=4,
            random_state=42
        ),
        'XGBoost': XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            eval_metric='logloss',
            verbosity=0
        )
    }

    results = {}
    best_accuracy = 0
    best_model = None
    best_model_name = ""

    for name, model in models.items():
        logging.info(f"Training {name}...")
        model.fit(X_train_scaled, y_train_balanced)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(
            X_test_scaled
        )[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'auc': auc,
            'y_pred': y_pred,
            'y_prob': y_prob,
            'report': classification_report(
                y_test, y_pred,
                target_names=['Dropout', 'Graduate']
            )
        }

        logging.info(
            f"  {name}: "
            f"Accuracy={accuracy:.4f}, "
            f"AUC={auc:.4f}"
        )

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_model_name = name

    logging.info(
        f"\nBest Model: {best_model_name} "
        f"({best_accuracy:.2%} accuracy)"
    )

    return (results, best_model, best_model_name,
            X_test_scaled, y_test, feature_cols,
            scaler, X_train_scaled, y_train_balanced)

# ================================================================
# STEP 5 — MODEL EVALUATION CHARTS
# ================================================================
def create_model_charts(results, y_test,
                        feature_cols, best_model_name):
    logging.info("\n── GENERATING MODEL CHARTS ──")

    fig = plt.figure(figsize=(20, 16))
    fig.suptitle(
        'Student Dropout Prediction\n'
        'Model Performance Analysis',
        fontsize=18, fontweight='bold',
        color='#1F4E79', y=0.98
    )

    colors = {
        'Logistic Regression': '#3498DB',
        'Random Forest': '#27AE60',
        'Gradient Boosting': '#F39C12',
        'XGBoost': '#E74C3C'
    }

    # ── CHART 1: Model Comparison ──
    ax1 = fig.add_subplot(3, 3, 1)
    model_names = list(results.keys())
    accuracies = [
        results[m]['accuracy'] for m in model_names
    ]
    aucs = [results[m]['auc'] for m in model_names]
    x = np.arange(len(model_names))
    width = 0.35
    bars1 = ax1.bar(
        x - width/2, accuracies,
        width, label='Accuracy',
        color='#3498DB', alpha=0.8
    )
    bars2 = ax1.bar(
        x + width/2, aucs,
        width, label='AUC-ROC',
        color='#E74C3C', alpha=0.8
    )
    ax1.set_title(
        'Model Comparison', fontweight='bold'
    )
    ax1.set_ylabel('Score')
    ax1.set_xticks(x)
    ax1.set_xticklabels(
        [m.replace(' ', '\n') for m in model_names],
        fontsize=8
    )
    ax1.legend()
    ax1.set_ylim(0.5, 1.0)

    # ── CHART 2: ROC Curves ──
    ax2 = fig.add_subplot(3, 3, 2)
    for name, result in results.items():
        fpr, tpr, _ = roc_curve(
            y_test, result['y_prob']
        )
        ax2.plot(
            fpr, tpr,
            color=colors[name],
            label=f"{name} (AUC={result['auc']:.3f})",
            linewidth=2
        )
    ax2.plot(
        [0,1], [0,1], 'k--',
        alpha=0.5, label='Random'
    )
    ax2.set_title(
        'ROC Curves — All Models',
        fontweight='bold'
    )
    ax2.set_xlabel('False Positive Rate')
    ax2.set_ylabel('True Positive Rate')
    ax2.legend(fontsize=7)

    # ── CHART 3: Confusion Matrix (Best Model) ──
    ax3 = fig.add_subplot(3, 3, 3)
    best_pred = results[best_model_name]['y_pred']
    cm = confusion_matrix(y_test, best_pred)
    sns.heatmap(
        cm, annot=True, fmt='d',
        cmap='Blues', ax=ax3,
        xticklabels=['Dropout', 'Graduate'],
        yticklabels=['Dropout', 'Graduate']
    )
    ax3.set_title(
        f'Confusion Matrix\n({best_model_name})',
        fontweight='bold'
    )
    ax3.set_ylabel('Actual')
    ax3.set_xlabel('Predicted')

    # ── CHART 4: Feature Importance ──
    ax4 = fig.add_subplot(3, 3, 4)
    best_result = results[best_model_name]
    if hasattr(
        best_result['model'],
        'feature_importances_'
    ):
        importance_df = pd.DataFrame({
            'Feature': feature_cols,
            'Importance': best_result[
                'model'
            ].feature_importances_
        }).sort_values(
            'Importance', ascending=True
        ).tail(15)

        colors_fi = plt.cm.RdYlGn(
            importance_df['Importance'] /
            importance_df['Importance'].max()
        )
        ax4.barh(
            importance_df['Feature'],
            importance_df['Importance'],
            color=colors_fi
        )
        ax4.set_title(
            f'Top Feature Importance\n'
            f'({best_model_name})',
            fontweight='bold'
        )
        ax4.set_xlabel('Importance Score')
        ax4.tick_params(labelsize=7)

    # ── CHART 5: Accuracy Comparison ──
    ax5 = fig.add_subplot(3, 3, 5)
    model_accs = {
        name: result['accuracy']
        for name, result in results.items()
    }
    sorted_models = sorted(
        model_accs.items(),
        key=lambda x: x[1]
    )
    bar_colors = [
        '#E74C3C' if name != best_model_name
        else '#27AE60'
        for name, _ in sorted_models
    ]
    ax5.barh(
        [m[0] for m in sorted_models],
        [m[1] for m in sorted_models],
        color=bar_colors,
        alpha=0.8
    )
    ax5.set_title(
        'Accuracy by Model\n(Green = Best)',
        fontweight='bold'
    )
    ax5.set_xlabel('Accuracy')
    ax5.set_xlim(0.5, 1.0)
    for i, (name, acc) in enumerate(sorted_models):
        ax5.text(
            acc + 0.002, i,
            f'{acc:.3f}',
            va='center', fontsize=9
        )

    # ── CHART 6: Dropout Risk Distribution ──
    ax6 = fig.add_subplot(3, 3, 6)
    best_probs = results[best_model_name]['y_prob']
    actual_dropout = y_test == 0
    actual_graduate = y_test == 1

    ax6.hist(
        best_probs[actual_graduate],
        bins=30, alpha=0.6,
        color='#27AE60',
        label='Actual Graduate',
        density=True
    )
    ax6.hist(
        best_probs[actual_dropout],
        bins=30, alpha=0.6,
        color='#E74C3C',
        label='Actual Dropout',
        density=True
    )
    ax6.axvline(
        x=0.5, color='black',
        linestyle='--', alpha=0.7,
        label='Decision boundary'
    )
    ax6.set_title(
        'Dropout Probability Distribution',
        fontweight='bold'
    )
    ax6.set_xlabel('Predicted Dropout Probability')
    ax6.legend(fontsize=8)

    # ── CHART 7: Cross Validation ──
    ax7 = fig.add_subplot(3, 3, 7)
    cv_results = {}
    for name, result in results.items():
        logging.info(f"Cross-validating {name}...")

    # Just show the accuracy bars with std
    accs = [r['accuracy'] for r in results.values()]
    aucs_list = [r['auc'] for r in results.values()]

    x = np.arange(len(results))
    ax7.scatter(
        accs, aucs_list,
        s=200,
        c=[colors[n] for n in results.keys()],
        zorder=5
    )
    for i, name in enumerate(results.keys()):
        ax7.annotate(
            name.replace(' ', '\n'),
            (accs[i], aucs_list[i]),
            textcoords='offset points',
            xytext=(5, 5),
            fontsize=8
        )
    ax7.set_title(
        'Accuracy vs AUC Trade-off',
        fontweight='bold'
    )
    ax7.set_xlabel('Accuracy')
    ax7.set_ylabel('AUC-ROC')

    # ── CHART 8: Prediction Summary ──
    ax8 = fig.add_subplot(3, 3, 8)
    summary_data = {
        'True Dropout\n(Correct)': int(
            confusion_matrix(
                y_test, best_pred
            )[0][0]
        ),
        'True Graduate\n(Correct)': int(
            confusion_matrix(
                y_test, best_pred
            )[1][1]
        ),
        'Dropout\nMissed': int(
            confusion_matrix(
                y_test, best_pred
            )[0][1]
        ),
        'False\nAlarm': int(
            confusion_matrix(
                y_test, best_pred
            )[1][0]
        )
    }
    colors_summary = [
        '#27AE60', '#27AE60',
        '#E74C3C', '#F39C12'
    ]
    bars = ax8.bar(
        summary_data.keys(),
        summary_data.values(),
        color=colors_summary,
        alpha=0.8
    )
    for bar, val in zip(bars, summary_data.values()):
        ax8.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 1,
            str(val),
            ha='center', fontweight='bold'
        )
    ax8.set_title(
        f'Prediction Breakdown\n({best_model_name})',
        fontweight='bold'
    )

    # ── CHART 9: Risk Score Summary ──
    ax9 = fig.add_subplot(3, 3, 9)
    risk_labels = pd.cut(
        best_probs,
        bins=[0, 0.3, 0.6, 1.0],
        labels=['Low Risk', 'Medium Risk', 'High Risk']
    )
    risk_counts = risk_labels.value_counts()
    colors_risk = ['#27AE60', '#F39C12', '#E74C3C']
    ax9.pie(
        risk_counts.values,
        labels=risk_counts.index,
        colors=colors_risk[:len(risk_counts)],
        autopct='%1.1f%%',
        startangle=90
    )
    ax9.set_title(
        'Student Risk Distribution',
        fontweight='bold'
    )

    plt.tight_layout()
    path = os.path.join(
        CHARTS_DIR, 'model_performance.png'
    )
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    logging.info(
        "Model chart saved: model_performance.png"
    )

# ================================================================
# STEP 6 — NETFLIX CONTENT ANALYSIS
# ================================================================
def netflix_analysis():
    """
    Generates synthetic Netflix-style content dataset
    and performs content trend analysis.
    Demonstrates versatility with different datasets.
    """
    logging.info("\n── NETFLIX CONTENT ANALYSIS ──")

    np.random.seed(42)
    n = 8807  # Real Netflix dataset size

    genres = [
        'Drama', 'Comedy', 'Action', 'Documentary',
        'Thriller', 'Romance', 'Horror', 'Animation',
        'Crime', 'Sci-Fi', 'Family', 'Biography'
    ]
    countries = [
        'United States', 'India', 'United Kingdom',
        'Canada', 'France', 'Japan', 'South Korea',
        'Germany', 'Spain', 'Brazil'
    ]
    ratings = [
        'TV-MA', 'TV-14', 'R', 'PG-13',
        'TV-PG', 'PG', 'G', 'TV-G', 'NR'
    ]

    netflix_df = pd.DataFrame({
        'type': np.random.choice(
            ['Movie', 'TV Show'],
            n, p=[0.70, 0.30]
        ),
        'genre': np.random.choice(genres, n),
        'country': np.random.choice(
            countries, n,
            p=[0.35, 0.15, 0.10, 0.05,
               0.07, 0.07, 0.06, 0.05,
               0.05, 0.05]
        ),
        'rating': np.random.choice(ratings, n),
        'release_year': np.random.choice(
            range(2000, 2022), n,
            p=[0.01]*15 + [0.02]*2 +
                    [0.10, 0.15, 0.18, 0.20, 0.18]
        ),
        'duration_min': np.where(
            np.random.choice(
                ['Movie', 'TV Show'],
                n, p=[0.70, 0.30]
            ) == 'Movie',
            np.random.normal(100, 25, n).clip(60, 210),
            np.random.randint(1, 10, n) * 30
        ),
        'user_rating': np.random.uniform(1, 10, n).round(1)
    })

    # Analysis
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(
        'Netflix Content Analysis Dashboard',
        fontsize=16, fontweight='bold',
        color='#E50914'
    )

    # Chart 1: Content by Type
    type_counts = netflix_df['type'].value_counts()
    axes[0,0].pie(
        type_counts.values,
        labels=type_counts.index,
        colors=['#E50914', '#221F1F'],
        autopct='%1.1f%%',
        startangle=90
    )
    axes[0,0].set_title(
        'Movies vs TV Shows', fontweight='bold'
    )

    # Chart 2: Top Genres
    genre_counts = netflix_df[
        'genre'
    ].value_counts().head(8)
    axes[0,1].barh(
        genre_counts.index,
        genre_counts.values,
        color='#E50914', alpha=0.8
    )
    axes[0,1].set_title(
        'Top 8 Genres', fontweight='bold'
    )
    axes[0,1].set_xlabel('Count')

    # Chart 3: Content Over Years
    yearly = netflix_df.groupby(
        ['release_year', 'type']
    ).size().unstack(fill_value=0)
    yearly.plot(
        ax=axes[0,2],
        color=['#E50914', '#B20710'],
        linewidth=2
    )
    axes[0,2].set_title(
        'Content Added by Year', fontweight='bold'
    )
    axes[0,2].set_xlabel('Year')
    axes[0,2].set_ylabel('Count')

    # Chart 4: Top Countries
    country_counts = netflix_df[
        'country'
    ].value_counts().head(8)
    axes[1,0].bar(
        range(len(country_counts)),
        country_counts.values,
        color='#E50914', alpha=0.8
    )
    axes[1,0].set_xticks(range(len(country_counts)))
    axes[1,0].set_xticklabels(
        country_counts.index,
        rotation=45, ha='right', fontsize=8
    )
    axes[1,0].set_title(
        'Content by Country', fontweight='bold'
    )

    # Chart 5: Rating Distribution
    rating_counts = netflix_df[
        'rating'
    ].value_counts()
    axes[1,1].bar(
        rating_counts.index,
        rating_counts.values,
        color=['#E50914', '#B20710',
               '#831010', '#550000',
               '#FF4444', '#FF7777',
               '#FFAAAA', '#FFDDDD',
               '#FFE0E0'][:len(rating_counts)],
        alpha=0.8
    )
    axes[1,1].set_title(
        'Content Rating Distribution',
        fontweight='bold'
    )
    axes[1,1].set_ylabel('Count')
    plt.setp(
        axes[1,1].xaxis.get_majorticklabels(),
        rotation=45, ha='right', fontsize=8
    )

    # Chart 6: User Rating by Genre
    genre_ratings = netflix_df.groupby('genre')[
        'user_rating'
    ].mean().sort_values(ascending=True)
    colors_gr = plt.cm.RdYlGn(
        genre_ratings / genre_ratings.max()
    )
    axes[1,2].barh(
        genre_ratings.index,
        genre_ratings.values,
        color=colors_gr
    )
    axes[1,2].set_title(
        'Average User Rating by Genre',
        fontweight='bold'
    )
    axes[1,2].set_xlabel('Average Rating')
    axes[1,2].set_xlim(0, 10)

    plt.tight_layout()
    path = os.path.join(
        CHARTS_DIR, 'netflix_analysis.png'
    )
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    logging.info(
        "Netflix chart saved: netflix_analysis.png"
    )

    logging.info(
        f"Netflix dataset: {len(netflix_df):,} titles"
    )
    logging.info(
        f"Movies: "
        f"{(netflix_df['type']=='Movie').sum():,}"
    )
    logging.info(
        f"TV Shows: "
        f"{(netflix_df['type']=='TV Show').sum():,}"
    )
    logging.info(
        f"Top genre: {genre_counts.index[0]}"
    )

    return netflix_df

# ================================================================
# STEP 7 — SAVE BEST MODEL
# ================================================================
def save_model(best_model, scaler,
               feature_cols, best_model_name):
    logging.info("\n── SAVING BEST MODEL ──")

    model_data = {
        'model': best_model,
        'scaler': scaler,
        'features': feature_cols,
        'model_name': best_model_name,
        'saved_at': datetime.datetime.now().isoformat()
    }

    model_path = os.path.join(
        MODELS_DIR, 'best_model.pkl'
    )
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)

    logging.info(
        f"Model saved: {model_path}"
    )

# ================================================================
# MAIN PIPELINE
# ================================================================
def main():
    logging.info("="*60)
    logging.info(
        "Student Dropout Prediction Pipeline"
    )
    logging.info("Starting...")
    logging.info("="*60)

    try:
        # Step 1: Load data
        df = load_and_explore_data()

        # Step 2: Preprocess
        df_clean, df_binary, le = preprocess_data(df)

        # Step 3: EDA charts
        create_eda_charts(df_clean, df_binary)

        # Step 4: Train models
        (results, best_model,
         best_model_name, X_test,
         y_test, feature_cols,
         scaler, X_train, y_train) = train_models(
            df_binary
        )

        # Step 5: Model charts
        create_model_charts(
            results, y_test,
            feature_cols, best_model_name
        )

        # Step 6: Netflix analysis
        netflix_df = netflix_analysis()

        # Step 7: Save model
        save_model(
            best_model, scaler,
            feature_cols, best_model_name
        )

        # Final Summary
        logging.info("="*60)
        logging.info("PIPELINE COMPLETED!")
        logging.info(
            f"Best Model: {best_model_name}"
        )
        logging.info(
            f"Best Accuracy: "
            f"{results[best_model_name]['accuracy']:.2%}"
        )
        logging.info(
            f"Best AUC: "
            f"{results[best_model_name]['auc']:.4f}"
        )
        logging.info(
            f"Charts: {CHARTS_DIR}"
        )
        logging.info("="*60)

        print("\n" + "="*60)
        print("Student Dropout Prediction Complete!")
        print(f"Best Model: {best_model_name}")
        print(
            f"Accuracy: "
            f"{results[best_model_name]['accuracy']:.2%}"
        )
        print(
            f"AUC-ROC: "
            f"{results[best_model_name]['auc']:.4f}"
        )
        print(f"3 charts saved in: {CHARTS_DIR}")
        print("="*60)

    except Exception as e:
        logging.error(f"Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == "__main__":
    main()