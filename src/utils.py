import os 
import sys

import numpy as np
import pandas as pd 
import dill  # used to create picke file
import pickle
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import GridSearchCV

from src.exception import CustomException

def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)

        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)

    except Exception as e:
        raise CustomException(e, sys)
    
def evaluate_models(X_train,y_train,X_test,y_test,models, param,cv):
    try:
        report = {}
        trained_models = {}
        tuning_results = {}
        
        for model_name, model in models.items():

            print("\n" + "=" * 75)
            print(f"Training Model: {model_name}")
            print("=" * 75)
            
            search = GridSearchCV(
                estimator=model,
                param_grid=param[model_name],
                scoring="f1",
                cv=cv,
                n_jobs=-1,
                refit=True,
                verbose=1,
                return_train_score=False,
            )
            search.fit(X_train, y_train)

            # GridSearchCV refits the best configuration on all X_train.
            best_model = search.best_estimator_
            
            # Predictions
            y_train_pred = best_model.predict(X_train)
            y_test_pred = best_model.predict(X_test)
                        

            # Get probability scores for ROC-AUC and PR-AUC
            if hasattr(best_model, "predict_proba"):
                y_test_proba = best_model.predict_proba(X_test)[:, 1]

            elif hasattr(best_model, "decision_function"):
                y_test_proba = best_model.decision_function(X_test)

            else:
                y_test_proba = None

            # Calculate classification metrics
            accuracy = accuracy_score(y_test, y_test_pred)

            precision = precision_score(
                y_test, y_test_pred, zero_division=0
            )

            recall = recall_score(
                y_test, y_test_pred, zero_division=0
            )

            f1 = f1_score(
                y_test, y_test_pred, zero_division=0
            )

            if y_test_proba is not None:
                roc_auc = roc_auc_score(y_test, y_test_proba)

                pr_auc = average_precision_score(
                    y_test, y_test_proba
                )
            else:
                roc_auc = np.nan
                pr_auc = np.nan

            # Store metrics
            report[model_name] = {
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1 Score": f1,
                "ROC-AUC": roc_auc,
                "PR-AUC": pr_auc
            }

            trained_models[model_name] = best_model
            tuning_results[model_name] = {
                "Best CV F1": search.best_score_,
                "Best Parameters": str(search.best_params_),
            }

            print(f"Best CV F1 : {search.best_score_:.4f}")
            print(f"Best params: {search.best_params_}")
            print(f"Test F1    : {f1:.4f}")

            # Classification Report
            print("\nClassification Report:")
            print(
                classification_report(
                    y_test,
                    y_test_pred,
                    labels=[0, 1],
                    target_names=["Stayed", "Churned"],
                    zero_division=0
                )
            )

            # Confusion Matrix
            cm = confusion_matrix(
                y_test,
                y_test_pred,
                labels=[0, 1]
            )

            cm_df = pd.DataFrame(
                cm,
                index=["Actual Stayed", "Actual Churned"],
                columns=["Predicted Stayed", "Predicted Churned"]
            )

            print("Confusion Matrix:")
            print(cm_df)

        # Print comparison report of all models
        report_df = pd.DataFrame(report).T.sort_values("F1 Score", ascending=False)

        print("\n" + "=" * 90)
        print("TUNED MODEL TEST-SET COMPARISON")
        print("=" * 90)

        print(report_df.to_string(
            float_format=lambda x: f"{x:.4f}"
        ))

        return report, trained_models, tuning_results

    except Exception as e:
        raise CustomException(e, sys)

    
# def load_object(file_path):
#     try:
#         with open(file_path, "rb") as file_obj:
#             return pickle.load(file_obj)
        
#     except Exception as e:
#         raise CustomException(e, sys)
    