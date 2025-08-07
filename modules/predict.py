import dill
import json
import logging
import os
import pandas as pd
from datetime import datetime
from glob import glob

path = os.environ.get('PROJECT_PATH', '.')

def load_model(path_file):
    """
     Функция загружает пайплайн с моделью из .pkl файла
    :param path_file: путь к файлу с моделью
    :return: пайплайн с моделью
    """
    with open(path_file, 'rb') as file:
        model = dill.load(file)
    return model

def load_test_file(path_file):
    """
    Функция загружает тестовые данные из .json файла
    :param path_file: путь к файлу с тестовыми данными
    :return: датафрейм с тестовыми данными
    """
    with open(path_file) as fin:
        form = json.load(fin)
        df = pd.DataFrame.from_dict([form])

    return df

def save_predictions(data, path_file):
    """
    Функция преобразует результаты предсказаний в датафрейм и сохраняет их в .csv файл
    :param data: список с результатами предсказаний по тестовым данным
    :param path_file: путь к файлу в который сохраняются предсказания
    """
    first, second = zip(*data)
    car_id = list(first)
    pred = list(second)
    df = pd.DataFrame({'car_id': car_id, 'pred': pred})
    df.to_csv(path_file, index=False)

def predict():
    """
    Основная функция, которая загружает модель и тестовые данные, делает предсказания
    и сохраняет результат в .csv файл
    """
    model = load_model(f'{path}/data/models/cars_pipe_202508071730.pkl')
    logging.info(f'The best model {type(model.named_steps["classifier"]).__name__} loaded')

    results = []

    for datapath in glob(f'{path}/data/test/*.json'):
        df_test = load_test_file(datapath)
        logging.info(f'Test data loaded, ID: {df_test["id"].iloc[0]}')
        pred = model.predict(df_test)
        logging.info(f'Prediction result for ID {df_test["id"].iloc[0]}: price is {pred[0]}')
        results.append((int(df_test["id"].iloc[0]), pred[0]))

    preds_filename = f'{path}/data/predictions/preds_{datetime.now().strftime("%Y%m%d%H%M")}.csv'
    save_predictions(results, preds_filename)
    logging.info(f'Predictions is saved as {preds_filename}')

if __name__ == '__main__':
    predict()
