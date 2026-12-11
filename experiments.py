"""Воспроизведение графиков: python experiments.py (из любой директории)."""
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main() -> None:

    root = Path(__file__).resolve().parent
    output = root / "report"
    # При повторном запуске папка report уже может существовать.
    output.mkdir(exist_ok=True)

    data_path = root / "brainsize.txt"
    frame = pd.read_csv(data_path, sep="\t", na_values=["NA"])

    features = ["FSIQ", "VIQ", "PIQ", "Weight", "Height"]
    sns.set_theme(style="whitegrid")

    # fig — всё изображение, axes — шесть областей в сетке 2 × 3.
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    # [[]] в []
    plots = axes.flatten()

    # enumerate() даёт номер области и название признака.
    # Например, PIQ имеет индекс 2 и попадёт в третью область верхнего ряда.
    for index, feature in enumerate(features):
        plot = plots[index]
        # Одна точка — один участник с известными значениями по обеим осям.
        # По X идёт выбранный признак, по Y — MRI_Count, цвет обозначает пол.
        sns.scatterplot(data=frame, x=feature, y="MRI_Count", hue="Gender", ax=plot)
        plot.set_title(f"{feature} and MRI_Count")

    # Для пяти признаков использовали пять областей. Шестую скрываем.
    plots[-1].set_visible(False)
    # Подбираем отступы для подписей, сохраняем PNG и закрываем фигуру.
    fig.tight_layout()
    fig.savefig(output / "scatter.png", dpi=160)
    plt.close(fig)

    columns = features + ["MRI_Count"]
    genders = ["Female", "Male"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for index, gender in enumerate(genders):
        # Оставляем строки только текущей группы генлера.
        group = frame[frame["Gender"] == gender]
        # кореляция между всеми стобцами
        correlation = group[columns].corr()
        plot = axes[index]
        sns.heatmap(
            correlation,
            annot=True,
            fmt=".2f",
            vmin=-1,
            vmax=1,
            center=0,
            cmap="coolwarm",
            square=True,
            ax=plot,
        )
        plot.set_title(gender)

    # Сохраняем обе карты в одном PNG и закрываем фигуру.
    fig.tight_layout()
    fig.savefig(output / "heatmap.png", dpi=160)
    plt.close(fig)


# Строим графики, когда запускаем файл напрямую через Python.
if __name__ == "__main__":
    main()
