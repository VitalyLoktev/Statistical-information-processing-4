from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXCEL_FILE = Path("Excel.xlsx")
SHEET_NAME = "country estimates"
MAX_ACF_LAG = 10

COLUMN_NAMES = [
    "iso3",
    "year",
    "sex",
    "age_est",
    "age_lower",
    "age_upper",
    "crude_est",
    "crude_lower",
    "crude_upper",
    "pop18plus",
]

def ensure_excel_file(path: Path) -> Path:
    if path.exists():
        print(f"Найден Excel-файл: {path.resolve()}")
        return path
    raise FileNotFoundError(
        f"Excel-файл не найден: {path.resolve()}\n"
        "Положите Excel.xlsx в ту же папку, что и этот .py файл."
    )

def load_country_estimates(path: Path) -> pd.DataFrame:
    data = pd.read_excel(
        path,
        sheet_name=SHEET_NAME,
        skiprows=2,
        names=COLUMN_NAMES,
        header=None,
    )
    for column in COLUMN_NAMES[3:]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["year"] = pd.to_numeric(data["year"], errors="coerce").astype("Int64")
    data["sex"] = data["sex"].astype(str).str.strip().str.lower()
    return data

def build_time_series(data: pd.DataFrame) -> pd.DataFrame:
    both = data[data["sex"] == "both sexes"].copy()
    rows = []
    for year, group in both.groupby("year", sort=True):
        weights = group["pop18plus"]
        weighted_age_prevalence = (group["age_est"] * weights).sum() / weights.sum() * 100
        rows.append(
            {
                "year": int(year),
                "weighted_age_pct": float(weighted_age_prevalence),
                "countries": int(group["iso3"].nunique()),
            }
        )
    return pd.DataFrame(rows).sort_values("year").reset_index(drop=True)

def serial_autocorrelation(values: np.ndarray, lag: int) -> float:
    mean_value = values.mean()
    numerator = np.sum((values[:-lag] - mean_value) * (values[lag:] - mean_value))
    denominator = np.sum((values - mean_value) ** 2)
    return float(numerator / denominator)

def calculate_acf(values: np.ndarray, max_lag: int = MAX_ACF_LAG) -> pd.DataFrame:
    n = len(values)
    lower_bound = -1 / n - 2 / np.sqrt(n)
    upper_bound = -1 / n + 2 / np.sqrt(n)
    rows = []
    for lag in range(1, max_lag + 1):
        r_value = serial_autocorrelation(values, lag)
        rows.append(
            {
                "lag": lag,
                "autocorrelation": r_value,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "significant": r_value < lower_bound or r_value > upper_bound,
            }
        )
    return pd.DataFrame(rows)

def fit_trend_models(values: np.ndarray) -> dict:
    n = len(values)
    t = np.arange(1, n + 1)
    models = {}
    for degree in [1, 2, 3]:
        coefficients = np.polyfit(t, values, degree)
        fitted = np.polyval(coefficients, t)
        models[f"Полином {degree}-го порядка"] = fitted
    log_values = np.log(values)
    log_slope, log_intercept = np.polyfit(t, log_values, 1)
    a = float(np.exp(log_intercept))
    b = float(np.exp(log_slope))
    models["Простая экспонента"] = a * b**t
    return models

def apply_report_style(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.set_facecolor("white")
    ax.grid(
        True,
        axis=grid_axis,
        linestyle=(0, (1, 2)),
        linewidth=0.8,
        color="#D0D0D0",
        alpha=0.8,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")

def plot_time_series_and_smoothing(years: np.ndarray, y: np.ndarray) -> None:
    series = pd.Series(y, index=years)
    ma3 = series.rolling(3, center=True).mean()
    ma5 = series.rolling(5, center=True).mean()
    t = np.arange(1, len(y) + 1)
    quadratic_trend = np.polyval(np.polyfit(t, y, 2), t)

    fig, ax = plt.subplots(figsize=(10.2, 5.8), dpi=130)
    fig.patch.set_facecolor("white")
    apply_report_style(ax)

    ax.plot(years, y, marker="o", linewidth=2.2, label="Исходный ряд")
    ax.plot(years, ma3, marker="s", linewidth=1.8, label="3-летняя скользящая средняя")
    ax.plot(years, ma5, marker="^", linewidth=1.8, label="5-летняя скользящая средняя")
    ax.plot(years, quadratic_trend, linestyle="--", linewidth=2.0, label="Квадратичный тренд")

    ax.set_title("Динамика распространённости недостаточной физической активности, 2000–2022 гг.", fontsize=14)
    ax.set_xlabel("Год")
    ax.set_ylabel("Распространённость, %")
    ax.legend(frameon=False)
    ax.set_xticks(years[::2])
    fig.tight_layout()
    plt.show()

def plot_chain_changes(years: np.ndarray, y: np.ndarray) -> None:
    changes = np.diff(y)
    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=130)
    fig.patch.set_facecolor("white")
    apply_report_style(ax, grid_axis="y")
    ax.bar(years[1:], changes, edgecolor="black", linewidth=0.8)
    ax.set_title("Цепные абсолютные приросты временного ряда", fontsize=14)
    ax.set_xlabel("Год")
    ax.set_ylabel("Прирост к предыдущему году, п.п.")
    ax.set_xticks(years[1::2])
    fig.tight_layout()
    plt.show()

def plot_acf(values: np.ndarray) -> None:
    acf_table = calculate_acf(values, MAX_ACF_LAG)
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=130)
    fig.patch.set_facecolor("white")
    apply_report_style(ax, grid_axis="y")

    ax.bar(acf_table["lag"], acf_table["autocorrelation"], edgecolor="black", linewidth=0.8)
    ax.axhline(acf_table["upper_bound"].iloc[0], linestyle="--", linewidth=1.4, label="95% границы")
    ax.axhline(acf_table["lower_bound"].iloc[0], linestyle="--", linewidth=1.4)
    ax.axhline(0, color="black", linewidth=1.0)
    ax.set_title("Выборочная коррелограмма", fontsize=14)
    ax.set_xlabel("Лаг k")
    ax.set_ylabel("rₖ")
    ax.set_xticks(acf_table["lag"])
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()

def plot_decomposition(years: np.ndarray, y: np.ndarray) -> None:
    t = np.arange(1, len(y) + 1)
    trend = np.polyval(np.polyfit(t, y, 2), t)
    raw_residual = y - trend
    cycle = pd.Series(raw_residual, index=years).rolling(5, center=True).mean().to_numpy()
    random_component = raw_residual - cycle

    fig, ax = plt.subplots(figsize=(10.2, 5.8), dpi=130)
    fig.patch.set_facecolor("white")
    apply_report_style(ax)
    ax.plot(years, y, marker="o", linewidth=2.2, label="Исходный ряд")
    ax.plot(years, trend, linestyle="--", linewidth=2.0, label="Тренд Tₜ")
    ax.set_title("Выделение трендовой составляющей", fontsize=14)
    ax.set_xlabel("Год")
    ax.set_ylabel("Распространённость, %")
    ax.set_xticks(years[::2])
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=130)
    fig.patch.set_facecolor("white")
    apply_report_style(ax)
    ax.plot(years, raw_residual, marker="o", linewidth=1.8, label="yₜ − Tₜ")
    ax.plot(years, cycle, marker="s", linewidth=1.8, label="Циклическая составляющая Cₜ")
    ax.axhline(0, color="black", linewidth=1.0)
    ax.set_title("Циклическая составляющая как 5-летняя средняя остатков тренда", fontsize=14)
    ax.set_xlabel("Год")
    ax.set_ylabel("Отклонение, п.п.")
    ax.set_xticks(years[::2])
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=130)
    fig.patch.set_facecolor("white")
    apply_report_style(ax)
    ax.plot(years, random_component, marker="o", linewidth=1.8, label="Остаточная компонента Rₜ")
    ax.axhline(0, color="black", linewidth=1.0)
    ax.set_title("Остаточная компонента после выделения тренда и цикла", fontsize=14)
    ax.set_xlabel("Год")
    ax.set_ylabel("Отклонение, п.п.")
    ax.set_xticks(years[::2])
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()

def plot_trend_models(years: np.ndarray, y: np.ndarray) -> None:
    models = fit_trend_models(y)
    fig, ax = plt.subplots(figsize=(10.2, 5.8), dpi=130)
    fig.patch.set_facecolor("white")
    apply_report_style(ax)

    ax.plot(years, y, marker="o", linewidth=2.4, label="Исходный ряд")
    for name, fitted in models.items():
        ax.plot(years, fitted, linewidth=1.6, label=name)

    ax.set_title("Сравнение основных моделей тренда", fontsize=14)
    ax.set_xlabel("Год")
    ax.set_ylabel("Распространённость, %")
    ax.set_xticks(years[::2])
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    plt.show()

def plot_residuals(years: np.ndarray, y: np.ndarray) -> None:
    t = np.arange(1, len(y) + 1)
    trend = np.polyval(np.polyfit(t, y, 2), t)
    residuals = y - trend

    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=130)
    fig.patch.set_facecolor("white")
    apply_report_style(ax)
    ax.plot(years, residuals, marker="o", linewidth=1.8)
    ax.axhline(0, color="black", linewidth=1.0)
    ax.set_title("Остатки квадратичной модели тренда", fontsize=14)
    ax.set_xlabel("Год")
    ax.set_ylabel("Остаток, п.п.")
    ax.set_xticks(years[::2])
    fig.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(8.4, 5.2), dpi=130)
    fig.patch.set_facecolor("white")
    apply_report_style(ax, grid_axis="y")
    ax.hist(residuals, bins=7, edgecolor="black", linewidth=0.8)
    ax.set_title("Гистограмма остатков квадратичной модели", fontsize=14)
    ax.set_xlabel("Остаток, п.п.")
    ax.set_ylabel("Число лет")
    fig.tight_layout()
    plt.show()

def main() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"

    excel_path = ensure_excel_file(EXCEL_FILE)
    data = load_country_estimates(excel_path)
    time_series = build_time_series(data)
    years = time_series["year"].to_numpy()
    y = time_series["weighted_age_pct"].to_numpy()

    plot_time_series_and_smoothing(years, y)
    plot_chain_changes(years, y)
    plot_acf(y)
    plot_decomposition(years, y)
    plot_trend_models(years, y)
    plot_residuals(years, y)

if __name__ == "__main__":
    main()