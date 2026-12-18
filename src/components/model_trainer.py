import sys
import os
from dataclasses import dataclass

from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor,AdaBoostRegressor
from xgboost import XGBRegressor

from sklearn.metrics import r2_score

from src.logger import logging
from src.exception import CustomException
from src.utils import evaluate_models,save_object


@dataclass
class ModelTrainerconfig :
    trained_model_obj_file_path : str = os.path.join("artifacts","model.pkl")

class ModelTrainer :
    def __init__(self):
        self.modeltrainerconfig = ModelTrainerconfig()

    def initiate_model_training(self,train_arr,test_arr):
        try :
            logging.info("using transformed train and test data")
            X_train, y_train = train_arr[:, :-1], train_arr[:, -1]
            X_test, y_test = test_arr[:, :-1], test_arr[:, -1]
            models = {
            "Linear Regression": LinearRegression(),
            "K-Neighbors Regressor": KNeighborsRegressor(),
            "Support Vector Regressor": SVR(),
            "Decision Tree": DecisionTreeRegressor(),
            "Random Forest Regressor": RandomForestRegressor(),
            "Gradient Boosting Regressor": GradientBoostingRegressor(),
            "XGBRegressor": XGBRegressor(), 
            "AdaBoost Regressor": AdaBoostRegressor()
            }

            model_report :dict = evaluate_models(X_train = X_train, X_test = X_test,y_train = y_train,y_test = y_test , models = models)

            best_model_score = max(sorted(model_report.values()))

            best_model_name = list(model_report.keys())[
                list(model_report.values()).index(best_model_score)
            ]

            best_model = models[best_model_name]

            if best_model_score < 0.6 :
                raise CustomException("no best model found")

            logging.info("found best model on both training and test data")

            save_object(
                file_path = self.modeltrainerconfig.trained_model_obj_file_path,
                obj = best_model
            )

            predicted = best_model.predict(X_test)

            r2 = r2_score(y_test,predicted)

            return r2



        except Exception as e :
            raise CustomException(e,sys)

