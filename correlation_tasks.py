"""Задачи второй части лабораторной: корреляционный анализ."""
from __future__ import annotations

import math

import pandas as pd

from grader_contracts.correlation_tasks import BrainCorrelationSummary, BrainDataInput


def analyze_brain_correlations(data: BrainDataInput) -> BrainCorrelationSummary:
    """Проанализируйте brainsize.txt.

    Разделите наблюдения по полу и для каждой группы вычислите корреляции
    признаков FSIQ, VIQ, PIQ, Weight, Height с MRI_Count методом Пирсона.
    В strongest_mri_feature верните название признака с наибольшим модулем
    корреляции с MRI_Count среди объединённых результатов двух групп.
    """
    # Читаем brainsize.txt по переданному пути. Столбцы разделены табуляцией.
    # Значения NA считаем пропусками, а таблицу сохраняем в frame.
    frame = pd.read_csv(data.csv_path, sep="\t", na_values=["NA"])

    # Для каждого из этих признаков посчитаем корреляцию с MRI_Count.
    features = [
        "FSIQ",    # Full Scale IQ — общий балл IQ по всему тесту
        "VIQ",     # Verbal IQ — балл за задания на словесное мышление
        "PIQ",     # Performance IQ — балл за невербальные задания
        "Weight",  # Вес участника
        "Height",  # Рост участника
    ]

    # По столбцу Gender разделяем строки на две группы.
    men = frame[frame["Gender"] == "Male"]  # Мужчины
    women = frame[frame["Gender"] == "Female"]  # Женщины

    men_correlations = {}
    women_correlations = {}
    for feature in features:
        # corr() — вычисляет коэффициент корреляции между двумя столбцами.
        men_coefficient = men[feature].corr(men["MRI_Count"], method="pearson")
        men_correlations[feature] = float(men_coefficient)

        women_coefficient = women[feature].corr(women["MRI_Count"], method="pearson")
        women_correlations[feature] = float(women_coefficient)

    strongest_feature = ""
    strongest_magnitude = -1.0
    for correlations in (women_correlations, men_correlations):
        # feature	coefficient	(FSIQ, 0.3257)
        for feature, coefficient in correlations.items():
            if not math.isfinite(coefficient):
                continue
            magnitude = abs(coefficient)
            if magnitude > strongest_magnitude:
                strongest_magnitude = magnitude
                strongest_feature = feature

    return BrainCorrelationSummary(
        men_count=len(men),
        women_count=len(women),
        women_mri_correlation=women_correlations,
        men_mri_correlation=men_correlations,
        strongest_mri_feature=strongest_feature,
    )
