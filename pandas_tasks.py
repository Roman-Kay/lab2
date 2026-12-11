"""Задачи первой части лабораторной: Pandas и Titanic."""
from __future__ import annotations

import pandas as pd

from grader_contracts.pandas_tasks import TitanicInput, TitanicSummary


def analyze_titanic(data: TitanicInput) -> TitanicSummary:
    """Выполните загрузку и анализ датасета Titanic.

    Нужно: посчитать пропуски, число пассажиров старше 30 лет, средний возраст
    и долю выживших по классам, а также пять наибольших тарифов по убыванию.
    """
    frame = pd.read_csv(data.csv_path)
    row_count = len(frame)

    missing_by_column = {}
    for column in frame.columns:
        # isna()	Проверяет, отсутствует ли значение
        missing = frame[column].isna()
        missing_by_column[column] = int(missing.sum())

    passengers_over_30 = frame["Age"] > 30
    adults_over_30_count = int(passengers_over_30.sum())

    mean_age_by_pclass = {}
    survival_rate_by_pclass = {}
    for pclass, passengers in frame.groupby("Pclass"):
        class_number = int(pclass)
        mean_age_by_pclass[class_number] = float(passengers["Age"].mean())
        survival_rate_by_pclass[class_number] = float(passengers["Survived"].mean())

    five_highest_fares = frame["Fare"].nlargest(5)
    highest_fares = five_highest_fares.astype(float).tolist()

    return TitanicSummary(
        row_count=row_count,
        missing_by_column=missing_by_column,
        adults_over_30_count=adults_over_30_count,
        mean_age_by_pclass=mean_age_by_pclass,
        survival_rate_by_pclass=survival_rate_by_pclass,
        highest_fares=highest_fares,
    )
