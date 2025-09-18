import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import dagshub

# Initialize DagsHub + MLflow
dagshub.init(repo_owner='zainabsaeed8055', repo_name='Experiments_with_MLflow', mlflow=True)
mlflow.set_tracking_uri("https://dagshub.com/zainabsaeed8055/Experiments_with_MLflow.mlflow")

# Load wine dataset
wine = load_wine()
X = wine.data
y = wine.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)

# Random Forest params
max_depth = 10
n_estimators = 5

# Experiment name
mlflow.set_experiment('YT-MLOPS-Exp-1')

with mlflow.start_run():
    # Train model
    rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=42)
    rf.fit(X_train, y_train)

    # Predictions
    y_pred = rf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Log metrics & params
    mlflow.log_metric('Accuracy', accuracy)
    mlflow.log_param('max_depth', max_depth)
    mlflow.log_param('N-estimators', n_estimators)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=wine.target_names,
                yticklabels=wine.target_names)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion_Matrix')

    # Save + log confusion matrix
    plt.savefig("Confusion-matrix.png")
    mlflow.log_artifact("Confusion-matrix.png")

    # Log this script itself
    mlflow.log_artifact(__file__)

    # Tags (must be in one dict)
    mlflow.set_tags({
        "Author": "Zainab",
        "Project": "Wine-Classification"
    })

    # ✅ Save + log model as artifact (instead of log_model)
    joblib.dump(rf, "Random-Forest-Model.pkl")
    mlflow.log_artifact("Random-Forest-Model.pkl", artifact_path="models")

    print("Accuracy:", accuracy)
