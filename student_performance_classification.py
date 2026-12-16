import os
import sys
import warnings
import matplotlib
matplotlib.use("Agg")            # saves charts to files; works without a display
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
# =====================================================================
# 0. SETTINGS  (change only this block if your file name/location differs)
# =====================================================================
FILE_PATH = "3. I-II BTECH R-21 SUPPLY TSHEETS JUNE-2026 (1).xlsx"
if len(sys.argv) > 1:                       # optional: path given on command line
    FILE_PATH = sys.argv[1]
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)
TARGET = "FinalPassedName"
GROUP_COL = "AdmissionNo"                   # used for leave-one-student-out validation
FEATURES = ["BranchCode", "CourseCode", "Batch", "ExtAbsentName"]
# Role of each of the 21 dataset columns
COLUMN_ROLES = {
    "Slno": (
        "Serial number",
        "Dropped - row counter (identifier)"),
    "ProgramName": (
        "Programme (B.TECH)",
        "Dropped - single constant value"),
    "BranchCode": (
        "Branch of the student",
        "INPUT FEATURE"),
    "Semester": (
        "Semester (I-II SEM)",
        "Dropped - single constant value"),
    "AdmissionNo": (
        "Unique student admission number",
        "Identifier / grouping key for validation"),
    "SectionName": (
        "Section name",
        "Dropped - completely empty"),
    "Name": (
        "Student name",
        "Dropped - identifier (shown in at-risk report only)"),
    "Batch": (
        "Student batch",
        "INPUT FEATURE"),
    "CourseCode": (
        "Course / subject code",
        "INPUT FEATURE"),
    "CourseName": (
        "Course / subject name",
        "Dropped - duplicates CourseCode (1-to-1)"),
10
    "CourseType": (
        "Theory / Lab",
        "Dropped - single constant value"),
    "ExtAbsentName": (
        "Present / Absent in external exam",
        "INPUT FEATURE"),
    "BeforeModerationTotalMarks": (
        "Marks before moderation",
        "Dropped - completely empty"),
    "Moderation1": (
        "Moderation flag",
        "Dropped - single constant value"),
    "FinalPassedName": (
        "Final result Pass / Fail",
        "TARGET VARIABLE"),
    "GrId": (
        "Grade id",
        "Excluded - data leakage (decided by the result)"),
    "Grade": (
        "Letter grade (FAIL / C / B ...)",
        "Excluded - data leakage ('FAIL' = Fail)"),
    "SGPA": (
        "Semester GPA",
        "Excluded - data leakage (only computed when passed)"),
    "CGPA": (
        "Cumulative GPA",
        "Excluded - data leakage (only computed when passed)"),
    "Gradepoints": (
        "Grade points",
        "Excluded - data leakage (0 for every Fail)"),
    "Credits": (
        "Credits earned",
        "Excluded - data leakage (0 for every Fail)"),
}
# =====================================================================
# 1. LOAD DATASET
# =====================================================================
df = pd.read_excel(FILE_PATH, sheet_name=0)
print("Dataset loaded successfully!")
print("Dataset shape  :", df.shape)
print("\nAll columns    :", df.columns.tolist())
print("\nHeader (first 5 records - all columns):")
print(df.head())
print("\nTail (last 5 records - all columns):")
print(df.tail())
print("\nData types and missing values per column:")
info = pd.DataFrame({"dtype": df.dtypes.astype(str),
                     "missing": df.isna().sum(),
                     "unique_values": df.nunique()})
print(info)
# =====================================================================
# 2. COLUMN AUDIT  (documents why each of the 21 columns is used / dropped)
# =====================================================================
missing_cols = [c for c in COLUMN_ROLES if c not in df.columns]
if missing_cols:
    raise ValueError("Columns not found in the Excel file: " + ", ".join(missing_cols))
audit = pd.DataFrame({
    "Column":       df.columns,
    "Description":  [COLUMN_ROLES.get(c, ("", ""))[0] for c in df.columns],
    "Role":         [COLUMN_ROLES.get(c, ("", ""))[1] for c in df.columns],
    "Missing":      df.isna().sum().values,
    "UniqueValues": df.nunique().values,
})
print("\n" + "=" * 70)
print("COLUMN AUDIT (21 columns)")
print("=" * 70)
print(audit.to_string(index=False))
audit.to_csv(os.path.join(OUT_DIR, "column_audit.csv"), index=False)
# =====================================================================
# 3. DATA PREPROCESSING
# =====================================================================
df = df.drop_duplicates().copy()
df = df.dropna(subset=[GROUP_COL, TARGET]).copy()
df[TARGET] = df[TARGET].astype(str).str.strip().str.title()
df = df[df[TARGET].isin(["Pass", "Fail"])].copy()
# =====================================================================
# 4. FEATURES AND TARGET
# =====================================================================
X = df[FEATURES].fillna("Unknown").astype(str)
11
y = df[TARGET]
groups = df[GROUP_COL].astype(str)
print("\nSelected features:", FEATURES)
print("\nTarget classes:\n", y.value_counts().to_string())
print("\nNumber of students:", groups.nunique())
print("Number of records :", len(df))
# =====================================================================
# 5. MODELS  (same preprocessing + same validation => fair comparison)
# =====================================================================
models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=2, random_state=42, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=50, max_depth=3, random_state=42, class_weight="balanced"),
}
def build_pipeline(classifier):
    pre = ColumnTransformer([("encoder", OneHotEncoder(handle_unknown="ignore"), FEATURES)])
    return Pipeline([("preprocessing", pre), ("classifier", classifier)])
# =====================================================================
# 6. TRAINING + LEAVE-ONE-STUDENT-OUT VALIDATION
#    (every student is predicted by a model that never saw that student)
# =====================================================================
cv = LeaveOneGroupOut()
LABELS = ["Pass", "Fail"]
results, all_preds, all_cms = [], {}, {}
for name, clf in models.items():
    print("\n" + "=" * 70)
    print("MODEL:", name)
    print("=" * 70)
    preds = cross_val_predict(build_pipeline(clf), X, y, groups=groups, cv=cv)
    all_preds[name] = preds
    acc = accuracy_score(y, preds)
    print(f"\nAccuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y, preds, labels=LABELS, zero_division=0))
    cm = confusion_matrix(y, preds, labels=LABELS)
    all_cms[name] = cm
    print("Confusion Matrix (rows = actual, cols = predicted; order: Pass, Fail):")
    print(pd.DataFrame(cm, index=["Actual Pass", "Actual Fail"],
                       columns=["Pred Pass", "Pred Fail"]))
    p, r, f, _ = precision_recall_fscore_support(
        y, preds, labels=["Fail"], average=None, zero_division=0)
    results.append({"Algorithm": name,
                    "Accuracy (%)": round(acc * 100, 2),
                    "Precision (Fail)": round(p[0], 2),
                    "Recall (Fail)": round(r[0], 2),
                    "F1-score (Fail)": round(f[0], 2)})
# =====================================================================
# 7. MODEL COMPARISON
# =====================================================================
comparison = pd.DataFrame(results)
print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)
print(comparison.to_string(index=False))
comparison.to_csv(os.path.join(OUT_DIR, "model_comparison.csv"), index=False)
# =====================================================================
# 8. RULE-BASED AT-RISK SUMMARY  (student-level, uses all failed records)
# =====================================================================
failed = df[df[TARGET] == "Fail"]
at_risk = (failed.groupby([GROUP_COL, "Name", "BranchCode"])
           .agg(FailedSubjects=("CourseCode", "count"),
                FailedCourses=("CourseName", lambda s: ", ".join(sorted(s))))
           .reset_index()
           .sort_values("FailedSubjects", ascending=False))
at_risk["RiskLevel"] = at_risk["FailedSubjects"].apply(
    lambda n: "High" if n >= 3 else ("Medium" if n == 2 else "Low"))
print("\n" + "=" * 70)
print("AT-RISK STUDENTS (rule-based: number of failed subjects)")
print("=" * 70)
print(at_risk.to_string(index=False))
at_risk.to_csv(os.path.join(OUT_DIR, "at_risk_students.csv"), index=False)
12
# =====================================================================
# 9. VISUALIZATIONS
# =====================================================================
colors = {"Pass": "#2e8b57", "Fail": "#d9534f"}
# 9.1 Pass / Fail distribution
counts = y.value_counts().reindex(LABELS)
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(counts.index, counts.values, color=[colors[c] for c in counts.index])
for i, v in enumerate(counts.values):
    ax.text(i, v + 0.2, str(v), ha="center")
ax.set_title("Pass / Fail distribution")
ax.set_ylabel("Number of records")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "01_pass_fail_distribution.png"), dpi=150)
plt.close(fig)
# 9.2 Course-wise results
ct = pd.crosstab(df["CourseName"], df[TARGET]).reindex(columns=LABELS, fill_value=0)
ax = ct.plot(kind="bar", stacked=True, figsize=(8, 5),
             color=[colors[c] for c in ct.columns])
ax.set_title("Course-wise Pass / Fail")
ax.set_xlabel("")
ax.set_ylabel("Number of records")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "02_course_wise_results.png"), dpi=150)
plt.close()
# 9.3 Branch-wise results
bt = pd.crosstab(df["BranchCode"], df[TARGET]).reindex(columns=LABELS, fill_value=0)
ax = bt.plot(kind="bar", stacked=True, figsize=(8, 5),
             color=[colors[c] for c in bt.columns])
ax.set_title("Branch-wise Pass / Fail")
ax.set_xlabel("")
ax.set_ylabel("Number of records")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "03_branch_wise_results.png"), dpi=150)
plt.close()
# 9.4 Confusion matrices (both algorithms)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (name, cm) in zip(axes, all_cms.items()):
    ax.imshow(cm, cmap="Blues")
    ax.set_title(name)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred Pass", "Pred Fail"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual Pass", "Actual Fail"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "04_confusion_matrices.png"), dpi=150)
plt.close(fig)
# 9.5 Decision Tree structure (trained on all records, for interpretation only)
dt_pipe = build_pipeline(DecisionTreeClassifier(
    max_depth=2, random_state=42, class_weight="balanced")).fit(X, y)
feat_names = dt_pipe.named_steps["preprocessing"].get_feature_names_out()
fig, ax = plt.subplots(figsize=(12, 6))
plot_tree(dt_pipe.named_steps["classifier"], feature_names=feat_names,
          class_names=dt_pipe.named_steps["classifier"].classes_,
          filled=True, rounded=True, fontsize=9, ax=ax)
ax.set_title("Decision Tree structure (full data, depth = 2)")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "05_decision_tree.png"), dpi=150)
plt.close(fig)
print("\nAll results and charts saved in the folder:", os.path.abspath(OUT_DIR))
