import pandas as pd
import numpy as np
import joblib
import json
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss
from pathlib import Path
from src.config import ConfigManager
from src.logger import logger

class ModelTrainer:
    def __init__(self):
        config_manager = ConfigManager()

        self.train_data_dir = config_manager.train_data_dir
        self.models_dir = config_manager.models_dir
        self.validation_models_dir = config_manager.validation_models_dir
        self.metrics_dir = Path(config_manager.metrics_dir)

        self.X_train_path = Path(self.train_data_dir) / "X_train.json"
        self.X_test_path = Path(self.train_data_dir) / "X_test.json"
        self.y_train_path = Path(self.train_data_dir) / "y_train.json"
        self.y_test_path = Path(self.train_data_dir) / "y_test.json"

    def load_train_data(self):
        """
        Загрузка данных из JSON-файлов.

        :return: X_train, X_test, y_train, y_test.
        """
        try:
            X_train = pd.read_json(self.X_train_path, orient='records')
            X_test = pd.read_json(self.X_test_path, orient='records')
            y_train = pd.read_json(self.y_train_path, orient='records').values.ravel()
            y_test = pd.read_json(self.y_test_path, orient='records').values.ravel()

            logger.info('Данные загружены.')
            return X_train, X_test, y_train, y_test
        except Exception as e:
            logger.error(f'Ошибка загрузки данных: {e}')
            return None, None, None, None

    def train_model(self, model_class, X_train, y_train, **kwargs):
        """
        Обучение модели.

        :param model_class: Класс модели.
        :param X_train: Обучающая выборка признаков.
        :param y_train: Обучающая выборка целевой переменной.
        :param kwargs: Дополнительные параметры для модели.
        :return: Обученная модель.
        """
        try:
            model = model_class(**kwargs)
            model.fit(X_train, y_train)
            logger.debug(f'{model_class.__name__} обучена.')
            return model
        except Exception as e:
            logger.error(f'Ошибка обучения {model_class.__name__}: {e}')
            return None

    def tune_hyperparameters(self, model_class, X_train, y_train, param_grid):
        """
        Настройка гиперпараметров модели.

        :param model_class: Класс модели.
        :param X_train: Обучающая выборка признаков.
        :param y_train: Обучающая выборка целевой переменной.
        :param param_grid: Сетка гиперпараметров.
        :return: Лучшая модель после настройки.
        """
        try:
            random_search = RandomizedSearchCV(
                model_class(),
                param_grid,
                cv=3,
                scoring="f1_macro",
                n_jobs=-1,
                n_iter=5,
                random_state=42,
            )
            random_search.fit(X_train, y_train)
            logger.debug(f'Гиперпараметры настроены для {model_class.__name__}. Лучшие параметры: {random_search.best_params_}')
            return random_search.best_estimator_
        except Exception as e:
            logger.error(f'Ошибка настройки гиперпараметров: {e}')
            return None

    def evaluate_model(self, model, X_test, y_test):
        """
        Оценка модели.

        :param model: Модель для оценки.
        :param X_test: Тестовая выборка признаков.
        :param y_test: Тестовая выборка целевой переменной.
        :return: Точность, F1-мера, ROC-AUC, log-loss, Brier score.
        """
        try:
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='macro')
            roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr')
            logloss = log_loss(y_test, y_proba)

            # Многоклассовый Brier score: среднее квадратов отклонений
            # предсказанных вероятностей от one-hot фактического класса.
            classes = list(model.classes_)
            onehot = np.zeros_like(y_proba)
            for index, cls in enumerate(classes):
                onehot[:, index] = (y_test == cls).astype(float)
            brier = float(np.mean(np.sum((y_proba - onehot) ** 2, axis=1)))

            logger.info(
                f'Точность: {accuracy:.3f}, F1-мера: {f1:.3f}, '
                f'ROC-AUC: {roc_auc:.3f}, log-loss: {logloss:.3f}, '
                f'Brier: {brier:.3f}'
            )
            return accuracy, f1, roc_auc, logloss, brier
        except Exception as e:
            logger.error(f'Ошибка оценки модели: {e}')
            return None, None, None, None, None

    def calibrate_model(self, model, X_train, y_train, method='sigmoid'):
        """Калибрует вероятности на кросс-валидации train-выборки.

        ``cv=5`` переобучает копию модели на фолдах и подбирает отображение
        вероятностей; test-сезон в калибровке не участвует.
        """
        try:
            calibrated = CalibratedClassifierCV(
                clone(model), method=method, cv=5
            )
            calibrated.fit(X_train, y_train)
            logger.debug(
                f'{type(model).__name__} откалибрована методом {method}'
            )
            return calibrated
        except Exception as e:
            logger.error(f'Ошибка калибровки {type(model).__name__}: {e}')
            return None

    def save_model(self, model, model_name, directory=None):
        """Сохранение модели в основную папку или в validation."""
        try:
            target = Path(directory or self.models_dir)
            target.mkdir(parents=True, exist_ok=True)
            model_path = target / f'{model_name}.pkl'
            joblib.dump(model, model_path)
            logger.info(f'Модель {model_name} сохранена в {model_path}')
        except Exception as e:
            logger.error(f'Ошибка сохранения модели: {e}')

    def evaluate_and_save(self, model, model_name, metrics, directory):
        """Пишет метрики (один раз) и сохраняет модель в нужную папку."""
        self.save_metrics(metrics, model_name)
        self.save_model(model, model_name, directory=directory)

    def save_metrics(self, metrics, model_name):
        """
        Сохранение метрик.

        :param metrics: Словарь с метриками.
        :param model_name: Имя модели.
        """
        try:
            metrics_path = self.metrics_dir / f'{model_name}_metrics.json'
            with open(metrics_path, 'w') as f:
                json.dump(metrics, f)
            logger.info(f'Метрики модели {model_name} сохранены в {metrics_path}')
        except Exception as e:
            logger.error(f'Ошибка сохранения метрик: {e}')

    def train_and_save_models(self):
        """
        Обучение, настройка и сохранение моделей.
        """
        # Загрузка данных
        X_train, X_test, y_train, y_test = self.load_train_data()
        if X_train is None or X_test is None or y_train is None or y_test is None:
            logger.error('Ошибка загрузки данных. Завершение работы.')
            return

        # Определение моделей и их параметров
        models = {
            'logistic_regression': (LogisticRegression, {'max_iter': 5000, 'solver': 'saga'}),
            'random_forest': (RandomForestClassifier, {'n_estimators': 100, 'random_state': 42}),
            'gradient_boosting': (GradientBoostingClassifier, {'n_estimators': 100, 'random_state': 42}),
            'xgboost': (XGBClassifier, {'n_estimators': 100, 'random_state': 42, 'eval_metric': 'logloss'}),
        }

        # Настройка гиперпараметров
        param_grids = {
            'logistic_regression': {'C': [0.1, 1, 10]},
            'random_forest': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20]},
            'gradient_boosting': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2]},
            'xgboost': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 0.2], 'max_depth': [3, 5, 7]},
        }

        # Обучение, настройка и оценка моделей
        for model_name, (model_class, kwargs) in models.items():
            model = self.train_model(model_class, X_train, y_train, **kwargs)
            if model is None:
                continue

            tuned_model = self.tune_hyperparameters(
                model_class, X_train, y_train, param_grids[model_name]
            )
            if tuned_model is None:
                continue

            accuracy, f1, roc_auc, logloss, brier = self.evaluate_model(
                tuned_model, X_test, y_test
            )
            calibrated_model = self.calibrate_model(
                tuned_model, X_train, y_train
            )
            evaluation_model = calibrated_model or tuned_model

            if calibrated_model is not None:
                c_acc, c_f1, c_roc, c_logloss, c_brier = self.evaluate_model(
                    calibrated_model, X_test, y_test
                )
                metrics = {
                    'accuracy': c_acc,
                    'f1': c_f1,
                    'roc_auc': c_roc,
                    'log_loss': c_logloss,
                    'brier': c_brier,
                    'log_loss_raw': logloss,
                    'brier_raw': brier,
                    'calibration': 'sigmoid',
                }
            else:
                metrics = {
                    'accuracy': accuracy,
                    'f1': f1,
                    'roc_auc': roc_auc,
                    'log_loss': logloss,
                    'brier': brier,
                    'calibration': None,
                }

            # 1. Модель для бэктеста: обучена только на train-сезоне,
            #    тестовый сезон она не видела.
            self.evaluate_and_save(
                evaluation_model,
                model_name,
                metrics,
                self.validation_models_dir,
            )

            # 2. Боевая модель: те же гиперпараметры, но обучена на всех
            #    завершённых сезонах. Метрики выше посчитаны на отложенном
            #    сезоне и к этой модели уже не относятся.
            X_all = pd.concat([X_train, X_test], ignore_index=True)
            y_all = np.concatenate([y_train, y_test])
            final_model = self.train_final_model(
                model_class, tuned_model, X_all, y_all
            )
            if final_model is not None:
                final_metrics = {
                    **metrics,
                    'final_fit': True,
                    'final_rows': int(len(X_all)),
                }
                self.evaluate_and_save(
                    final_model, model_name, final_metrics, self.models_dir
                )

    def train_final_model(self, model_class, tuned_model, X_all, y_all):
        """Переобучает модель с лучшими гиперпараметрами на всех данных."""
        try:
            params = tuned_model.get_params()
            base = model_class(**params)
            base.fit(X_all, y_all)
            calibrated = self.calibrate_model(base, X_all, y_all)
            logger.info(
                'Финальная модель %s обучена на %s матчах',
                model_class.__name__,
                len(X_all),
            )
            return calibrated or base
        except Exception as e:
            logger.error(f'Ошибка финального обучения: {e}')
            return None


if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.train_and_save_models()
