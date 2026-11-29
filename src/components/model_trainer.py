import os
import sys 
import pandas as pd
from dataclasses import dataclass 

from src.utils import save_object,evaluate_models
from src.exception import CustomException
from src.logger import logging

# Classification Algorithms
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from sklearn.model_selection import StratifiedKFold, cross_validate

@dataclass
class ModelTrainerConfig:
    trained_model_file_path=os.path.join("artifacts","model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config=ModelTrainerConfig()

    def initiate_model_trainer(self,train_array,test_array):
        try:
            logging.info("Splitting training and test input data")
            X_train,y_train,X_test,y_test=(
                train_array[:,:-1],
                train_array[:,-1],
                test_array[:,:-1],  
                test_array[:,-1] 
            )
            
            models = {
 
                 "Logistic Regression": LogisticRegression(
                     max_iter=1000,
                     random_state=42
                 ),
 
                 "Decision Tree": DecisionTreeClassifier(
                     random_state=42
                 ),
 
                 "Random Forest": RandomForestClassifier(
                     random_state=42,
                     n_jobs=-1
                 ),
 
                 "Extra Trees": ExtraTreesClassifier(
                     random_state=42,
                     n_jobs=-1
                 ),
 
                 "Gradient Boosting": GradientBoostingClassifier(
                     random_state=42
                 ),
 
                 "AdaBoost": AdaBoostClassifier(
                     random_state=42
                 ),
 
                 "KNN": KNeighborsClassifier(
                 ),
 
                 "SVM": SVC(
                     probability=True,
                     random_state=42
                 ),
 
                 "XGBoost": XGBClassifier(
                     random_state=42,
                     eval_metric="logloss",
                     n_jobs=-1
                 ),
 
                 "CatBoost": CatBoostClassifier(
                     random_seed=42,
                     verbose=False,
                     thread_count=1,
                     allow_writing_files=False
                 )
             }           
            
            params = {
                "Logistic Regression": {
                    "C": [0.1, 1.0, 10.0],
                },
                "Decision Tree": {
                    "criterion": ["gini", "entropy"],
                    "max_depth": [None, 10],
                    "min_samples_leaf": [1, 2],
                },
                "Random Forest": {
                    "n_estimators": [100, 200],
                    "max_depth": [None, 10],
                    "min_samples_leaf": [1, 2],
                },
                "Extra Trees": {
                    "n_estimators": [100, 200],
                    "max_depth": [None, 10],
                    "min_samples_leaf": [1, 2],
                },
                "Gradient Boosting": {
                    "n_estimators": [100, 200],
                    "learning_rate": [0.05, 0.1],
                    "max_depth": [2, 3],
                },
                "AdaBoost": {
                    "n_estimators": [50, 100, 200],
                    "learning_rate": [0.01, 0.1, 1.0],
                },
                "KNN": {
                    "n_neighbors": [5, 7, 9],
                    "weights": ["uniform", "distance"],
                },
                "SVM": {
                    "C": [0.5, 1.0, 5.0],
                    "kernel": ["linear", "rbf"],
                },
                "XGBoost": {
                    "n_estimators": [100, 200],
                    "max_depth": [3, 5],
                    "learning_rate": [0.03, 0.1],
                },
                "CatBoost": {
                    "iterations": [100, 200],
                    "depth": [4, 6],
                    "learning_rate": [0.03, 0.1],
                },
            }
            
            
            # 5-Fold Stratified Cross-Validation
            logging.info("Starting 5-Fold Cross-Validation")

            cv = StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=42
            )
            

            logging.info("Starting GridSearchCV hyperparameter tuning for all classifiers")
            model_report, trained_models, tuning_results = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=models,
                param=params,
                cv=cv
            )

            os.makedirs("reports", exist_ok=True)

            tuned_df = pd.DataFrame.from_dict(model_report, orient="index")
            tuned_df.index.name = "Model"
            tuned_df.to_csv("reports/tuned_model_results.csv")

            tuning_df = pd.DataFrame.from_dict(tuning_results, orient="index")
            tuning_df.index.name = "Model"
            tuning_df.to_csv("reports/hyperparameter_tuning_results.csv")

            # Choose the model with the highest cross-validated F1, NOT test F1.
            best_model_name = max(
                tuning_results,
                key=lambda name: tuning_results[name]["Best CV F1"],
            )
            best_model = trained_models[best_model_name]
            best_cv_f1 = tuning_results[best_model_name]["Best CV F1"]
            final_test_f1 = model_report[best_model_name]["F1 Score"]

            print("\n" + "=" * 75)
            print("BEST TUNED MODEL")
            print("=" * 75)
            print(f"Model            : {best_model_name}")
            print(f"Best 5-Fold CV F1: {best_cv_f1:.4f}")
            print(f"Final Test F1    : {final_test_f1:.4f}")
            print(f"Best Parameters  : {tuning_results[best_model_name]['Best Parameters']}")

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model,
            )
            logging.info("Best tuned model saved successfully")

            # Keep the existing return pattern: model and its held-out test F1.
            return best_model, final_test_f1

        except Exception as e:
            raise CustomException(e, sys)
            
            

        #     scoring = {
        #         "accuracy": "accuracy",
        #         "precision": "precision",
        #         "recall": "recall",
        #         "f1": "f1",
        #         "roc_auc": "roc_auc",
        #         "pr_auc": "average_precision"
        #     }

        #     cv_results = {}

        #     for model_name, model in models.items():

        #         scores = cross_validate(
        #             estimator=model,
        #             X=X_train,
        #             y=y_train,
        #             cv=cv,
        #             scoring=scoring,
        #             n_jobs=1
        #         )

        #         cv_results[model_name] = {
        #             "Accuracy": scores["test_accuracy"].mean(),
        #             "Precision": scores["test_precision"].mean(),
        #             "Recall": scores["test_recall"].mean(),
        #             "F1 Score": scores["test_f1"].mean(),
        #             "ROC-AUC": scores["test_roc_auc"].mean(),
        #             "PR-AUC": scores["test_pr_auc"].mean()
        #         }

        #         print(f"\n{model_name}")
        #         for metric, value in cv_results[model_name].items():
        #             print(f"{metric:12}: {value:.4f}")

        #     # Save Cross-Validation results
        #     os.makedirs("reports", exist_ok=True)
            
        #     import pandas as pd

        #     cv_df = pd.DataFrame.from_dict(
        #         cv_results,
        #         orient="index"
        #     )

        #     cv_df.index.name = "Model"

        #     cv_df.to_csv("reports/baseline_cv_results.csv")

        #     print("\nBaseline Cross-Validation results saved successfully!")
                        

        #     logging.info("Model training started")

        #     # Evaluate all models
        #     model_report, trained_models = evaluate_models(
        #         X_train=X_train,
        #         y_train=y_train,
        #         X_test=X_test,
        #         y_test=y_test,
        #         models=models, 
        #         param=params
        #     )
            
        #     import pandas as pd
        #     os.makedirs("reports", exist_ok=True)

        #     baseline_df = pd.DataFrame.from_dict(
        #         model_report,
        #         orient="index"
        #     )

        #     baseline_df.index.name = "Model"

        #     baseline_df.to_csv(
        #         "reports/baseline_model_results.csv"
        #     )

        #     print("\nBaseline model results saved successfully!")

        #     # Select best model using F1 Score
        #     best_model_name = max(
        #         model_report,
        #         key=lambda name: model_report[name]["F1 Score"]
        #     )

        #     best_model_score = model_report[best_model_name]["F1 Score"]

        #     best_model = trained_models[best_model_name]

        #     print("\n" + "=" * 75)
        #     print("BEST MODEL DETAILS")
        #     print("=" * 75)

        #     print(f"Best Model Name : {best_model_name}")
        #     print(f"Best F1 Score   : {best_model_score:.4f}")

        #     print("\nBest Model All Metrics:")

        #     for metric_name, score in model_report[best_model_name].items():
        #         print(f"{metric_name:12}: {score:.4f}")

        #     logging.info(
        #         f"Best model found: {best_model_name} "
        #         f"with F1 Score: {best_model_score}"
        #     )

        #     # Save best model
        #     save_object(
        #         file_path=self.model_trainer_config.trained_model_file_path,
        #         obj=best_model
        #     )

        #     logging.info("Best model saved successfully")

        #     # Return best model and its F1 score
        #     return best_model, best_model_score

        # except Exception as e:

        #     raise CustomException(e, sys)