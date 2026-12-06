import os
import json
import time
import joblib
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from preprocessing import extract_features


# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# 0 = No Stone
# 1 = Stone
CLASS_FOLDERS = {
    "Normal": 0,
    "stone": 1
}


# ---------------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------------

def load_dataset():

    features = []
    labels = []

    total = 0

    print("\n======================================")
    print(" KIDNEY STONE DETECTION - TRAINING")
    print("======================================\n", flush=True)

    for folder_name, label in CLASS_FOLDERS.items():

        folder_path = os.path.join(DATASET_DIR, folder_name)

        if not os.path.exists(folder_path):
            raise FileNotFoundError(
                f"Dataset folder not found: {folder_path}"
            )

        image_files = []

        for root, _, files in os.walk(folder_path):
            for file in files:
                if file.lower().endswith(IMAGE_EXTENSIONS):
                    image_files.append(os.path.join(root, file))

        print(
            f"{folder_name}: {len(image_files)} images found",
            flush=True
        )

        for index, image_path in enumerate(image_files, start=1):

            try:
                feature_vector = extract_features(image_path)

                features.append(feature_vector)
                labels.append(label)

                total += 1

                # Show progress every 100 images
                if index % 100 == 0:
                    print(
                        f"  Processed {index}/{len(image_files)} "
                        f"from {folder_name}",
                        flush=True
                    )

            except Exception as e:
                print(
                    f"  Skipped: {os.path.basename(image_path)} | {e}",
                    flush=True
                )

    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)

    print("\n--------------------------------------")
    print(f"Total usable images: {total}")
    print(f"Feature vector size: {X.shape[1]}")
    print("--------------------------------------\n")

    return X, y


# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------

def calculate_metrics(model, X, y):

    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)
    precision = precision_score(y, predictions, zero_division=0)
    recall = recall_score(y, predictions, zero_division=0)
    f1 = f1_score(y, predictions, zero_division=0)

    roc_auc = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)[:, 1]
        roc_auc = roc_auc_score(y, probabilities)

    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        roc_auc = roc_auc_score(y, scores)

    cm = confusion_matrix(y, predictions).tolist()

    return {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4) if roc_auc is not None else None,
        "confusion_matrix": cm
    }


# ---------------------------------------------------------
# MAIN TRAINING
# ---------------------------------------------------------

def main():

    start_time = time.time()

    # Load images and features
    X, y = load_dataset()

    print("Creating train / validation / test split...\n", flush=True)

    # 70% train, 15% validation, 15% test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.15,
        stratify=y,
        random_state=42
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.17647,
        stratify=y_train_val,
        random_state=42
    )

    print(f"Training samples   : {len(X_train)}")
    print(f"Validation samples : {len(X_val)}")
    print(f"Test samples       : {len(X_test)}\n")


    # -----------------------------------------------------
    # MODEL 1: LINEAR SVM
    # -----------------------------------------------------

    print("======================================")
    print("MODEL 1: LINEAR SVM")
    print("======================================", flush=True)

    svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LinearSVC(
                class_weight="balanced",
                max_iter=5000,
                random_state=42
            )
        )
    ])

    svm_parameters = {
        "classifier__C": [0.01, 0.1, 1.0, 10.0]
    }

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    svm_search = GridSearchCV(
        svm_pipeline,
        svm_parameters,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    svm_search.fit(X_train, y_train)

    best_svm = svm_search.best_estimator_

    print("\nBest SVM parameters:")
    print(svm_search.best_params_)

    print(
        f"Best CV F1: {svm_search.best_score_:.4f}\n"
    )

    svm_val_metrics = calculate_metrics(
        best_svm,
        X_val,
        y_val
    )

    print("SVM Validation Results:")
    print(svm_val_metrics)


    # -----------------------------------------------------
    # MODEL 2: RANDOM FOREST
    # -----------------------------------------------------

    print("\n======================================")
    print("MODEL 2: RANDOM FOREST")
    print("======================================", flush=True)

    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=None,
        min_samples_split=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    rf.fit(X_train, y_train)

    rf_val_metrics = calculate_metrics(
        rf,
        X_val,
        y_val
    )

    print("Random Forest Validation Results:")
    print(rf_val_metrics)


    # -----------------------------------------------------
    # SELECT MODEL USING VALIDATION F1
    # -----------------------------------------------------

    print("\n======================================")
    print("MODEL COMPARISON")
    print("======================================")

    print(
        f"SVM F1           : {svm_val_metrics['f1']:.4f}"
    )

    print(
        f"Random Forest F1 : {rf_val_metrics['f1']:.4f}"
    )

    if svm_val_metrics["f1"] >= rf_val_metrics["f1"]:

        selected_model = best_svm
        selected_name = "Linear SVM"

    else:

        selected_model = rf
        selected_name = "Random Forest"

    print(
        f"\nSelected model: {selected_name}"
    )


    # -----------------------------------------------------
    # FINAL MODEL
    # -----------------------------------------------------

    print("\n======================================")
    print("FINAL MODEL TRAINING")
    print("======================================", flush=True)

    # Train selected model using train + validation data
    X_final_train = np.concatenate(
        [X_train, X_val],
        axis=0
    )

    y_final_train = np.concatenate(
        [y_train, y_val],
        axis=0
    )

    selected_model.fit(
        X_final_train,
        y_final_train
    )


    # -----------------------------------------------------
    # PROBABILITY CALIBRATION
    # -----------------------------------------------------

    print("\nCalibrating prediction confidence...", flush=True)

    # LinearSVC does not naturally provide probabilities.
    # Calibration gives the frontend a probability/confidence value.

    if selected_name == "Linear SVM":

        final_model = CalibratedClassifierCV(
            estimator=selected_model,
            method="sigmoid",
            cv=3
        )

        final_model.fit(
            X_final_train,
            y_final_train
        )

    else:

        final_model = selected_model


    # -----------------------------------------------------
    # TEST EVALUATION
    # -----------------------------------------------------

    print("\n======================================")
    print("FINAL TEST EVALUATION")
    print("======================================", flush=True)

    test_metrics = calculate_metrics(
        final_model,
        X_test,
        y_test
    )

    print(
        f"Accuracy  : {test_metrics['accuracy']:.4f}"
    )

    print(
        f"Precision : {test_metrics['precision']:.4f}"
    )

    print(
        f"Recall    : {test_metrics['recall']:.4f}"
    )

    print(
        f"F1 Score  : {test_metrics['f1']:.4f}"
    )

    print(
        f"ROC-AUC   : {test_metrics['roc_auc']}"
    )

    print(
        f"Confusion Matrix: "
        f"{test_metrics['confusion_matrix']}"
    )


    # -----------------------------------------------------
    # SAVE MODEL
    # -----------------------------------------------------

    model_path = os.path.join(
        MODEL_DIR,
        "kidney_stone_model.joblib"
    )

    joblib.dump(
        final_model,
        model_path
    )


    # -----------------------------------------------------
    # SAVE METRICS
    # -----------------------------------------------------

    metrics = {

        "dataset": {
            "total": int(len(X)),
            "normal": int(np.sum(y == 0)),
            "stone": int(np.sum(y == 1))
        },

        "split": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test))
        },

        "selected_model": selected_name,

        "models": {

            "linear_svm": {
                "best_parameters": svm_search.best_params_,
                "cross_validation_f1":
                    round(float(svm_search.best_score_), 4),
                "validation":
                    svm_val_metrics
            },

            "random_forest": {
                "validation":
                    rf_val_metrics
            }
        },

        "test": test_metrics,

        "training_time_seconds":
            round(time.time() - start_time, 2)
    }

    metrics_path = os.path.join(
        MODEL_DIR,
        "metrics.json"
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )


    print("\n======================================")
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("======================================")

    print(f"\nModel saved to:")
    print(model_path)

    print(f"\nMetrics saved to:")
    print(metrics_path)

    print(
        f"\nTotal training time: "
        f"{metrics['training_time_seconds']} seconds"
    )


if __name__ == "__main__":
    main()