from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

EXCEL_FILE = Path("Excel.xlsx")
SHEET_NAME = "country estimates"
ALPHA = 0.05
IRWIN_CRITICAL_APPROX = 1.30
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
    grouped_rows = []
    for year, group in both.groupby("year", sort=True):
        weights = group["pop18plus"]
        weighted_age_prevalence = (group["age_est"] * weights).sum() / weights.sum() * 100
        weighted_crude_prevalence = (group["crude_est"] * weights).sum() / weights.sum() * 100
        simple_country_mean = group["age_est"].mean() * 100
        grouped_rows.append(
            {
                "year": int(year),
                "weighted_age_pct": float(weighted_age_prevalence),
                "weighted_crude_pct": float(weighted_crude_prevalence),
                "simple_country_mean_pct": float(simple_country_mean),
                "countries": int(group["iso3"].nunique()),
                "population_18plus": float(weights.sum()),
            }
        )
    return pd.DataFrame(grouped_rows).sort_values("year").reset_index(drop=True)

def add_dynamics(time_series: pd.DataFrame) -> pd.DataFrame:
    result = time_series.copy()
    y = result["weighted_age_pct"].to_numpy()
    result["chain_abs_change"] = np.r_[np.nan, np.diff(y)]
    result["base_abs_change"] = y - y[0]
    result["chain_growth_rate_pct"] = np.r_[np.nan, y[1:] / y[:-1] * 100]
    result["base_growth_rate_pct"] = y / y[0] * 100
    result["chain_increase_rate_pct"] = result["chain_growth_rate_pct"] - 100
    result["base_increase_rate_pct"] = result["base_growth_rate_pct"] - 100
    return result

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

def durbin_watson_statistic(values: np.ndarray) -> float:
    centered = values - values.mean()
    return float(np.sum(np.diff(centered) ** 2) / np.sum(centered**2))

def compare_halves_trend_test(values: np.ndarray) -> dict:
    n = len(values)
    first_part = values[: n // 2]
    second_part = values[n // 2 :]
    test = stats.ttest_ind(first_part, second_part, equal_var=False)
    return {
        "n1": len(first_part),
        "n2": len(second_part),
        "mean1": float(first_part.mean()),
        "mean2": float(second_part.mean()),
        "var1": float(first_part.var(ddof=1)),
        "var2": float(second_part.var(ddof=1)),
        "t_statistic": float(test.statistic),
        "p_value": float(test.pvalue),
    }

def foster_stuart_trend_test(values: np.ndarray) -> dict:
    p_values = []
    q_values = []
    for index, value in enumerate(values):
        if index == 0:
            p_values.append(0)
            q_values.append(0)
        else:
            previous_values = values[:index]
            p_values.append(1 if value < previous_values.min() else 0)
            q_values.append(1 if value > previous_values.max() else 0)
    numerator = float(np.sum(np.array(p_values) - np.array(q_values)))
    denominator = float(2 * np.sum(1 / np.arange(2, len(values) + 1)))
    statistic = numerator / denominator
    t_critical = float(stats.t.ppf(1 - ALPHA, len(values) - 1))
    return {
        "p_sum": int(sum(p_values)),
        "q_sum": int(sum(q_values)),
        "numerator": numerator,
        "denominator": denominator,
        "t_statistic": statistic,
        "absolute_t_statistic": abs(statistic),
        "t_critical": t_critical,
    }

def calculate_irwin(values: np.ndarray, years: np.ndarray) -> pd.DataFrame:
    sigma = values.std(ddof=1)
    irwin_values = np.abs(np.diff(values)) / sigma
    return pd.DataFrame(
        {
            "year": years[1:],
            "difference_with_previous": np.diff(values),
            "lambda_irwin": irwin_values,
            "anomaly": irwin_values > IRWIN_CRITICAL_APPROX,
        }
    )

def moving_average_errors(values: np.ndarray, years: np.ndarray, window: int) -> dict:
    series = pd.Series(values, index=years)
    smoothed = series.rolling(window, center=True).mean()
    mask = ~smoothed.isna()
    errors = series[mask] - smoothed[mask]
    return {
        "window": window,
        "available_levels": int(mask.sum()),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
    }

def fit_trend_models(values: np.ndarray) -> dict:
    n = len(values)
    t = np.arange(1, n + 1)
    tss = np.sum((values - values.mean()) ** 2)
    results = {}

    for degree in [1, 2, 3]:
        coefficients = np.polyfit(t, values, degree)
        fitted = np.polyval(coefficients, t)
        rss = np.sum((values - fitted) ** 2)
        k = degree + 1
        r_squared = 1 - rss / tss
        adjusted_r_squared = 1 - (1 - r_squared) * (n - 1) / (n - k)
        results[f"polynomial_{degree}"] = {
            "name": f"Полином {degree}-го порядка",
            "coefficients": coefficients,
            "fitted": fitted,
            "parameters_count": k,
            "rss": float(rss),
            "r_squared": float(r_squared),
            "adjusted_r_squared": float(adjusted_r_squared),
            "rmse": float(np.sqrt(rss / n)),
            "mae": float(np.mean(np.abs(values - fitted))),
        }

    log_values = np.log(values)
    log_slope, log_intercept = np.polyfit(t, log_values, 1)
    a = float(np.exp(log_intercept))
    b = float(np.exp(log_slope))
    fitted = a * b**t
    rss = np.sum((values - fitted) ** 2)
    k = 2
    r_squared = 1 - rss / tss
    adjusted_r_squared = 1 - (1 - r_squared) * (n - 1) / (n - k)
    results["exponential"] = {
        "name": "Простая экспоненциальная модель",
        "coefficients": np.array([a, b]),
        "fitted": fitted,
        "parameters_count": k,
        "rss": float(rss),
        "r_squared": float(r_squared),
        "adjusted_r_squared": float(adjusted_r_squared),
        "rmse": float(np.sqrt(rss / n)),
        "mae": float(np.mean(np.abs(values - fitted))),
    }
    return results

def runs_test_around_median(values: np.ndarray) -> dict:
    median = np.median(values)
    signs = [1 if value > median else -1 if value < median else 0 for value in values]
    signs = [sign for sign in signs if sign != 0]
    runs = 1 + sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1])
    n1 = sum(1 for sign in signs if sign == 1)
    n2 = sum(1 for sign in signs if sign == -1)
    n = n1 + n2
    expected_runs = 2 * n1 * n2 / n + 1
    variance_runs = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n**2 * (n - 1))
    z_value = (runs - expected_runs) / np.sqrt(variance_runs)
    return {
        "median": float(median),
        "runs": int(runs),
        "n_plus": int(n1),
        "n_minus": int(n2),
        "expected_runs": float(expected_runs),
        "variance_runs": float(variance_runs),
        "z_value": float(z_value),
    }

def turning_points_test(values: np.ndarray) -> dict:
    n = len(values)
    turning_points = 0
    for i in range(1, n - 1):
        if (values[i - 1] < values[i] > values[i + 1]) or (values[i - 1] > values[i] < values[i + 1]):
            turning_points += 1
    expected = 2 * (n - 2) / 3
    variance = (16 * n - 29) / 90
    z_value = (turning_points - expected) / np.sqrt(variance)
    return {
        "turning_points": int(turning_points),
        "expected_turning_points": float(expected),
        "variance_turning_points": float(variance),
        "z_value": float(z_value),
    }

def residual_diagnostics(residuals: np.ndarray) -> dict:
    n = len(residuals)
    mean_value = float(residuals.mean())
    standard_deviation = float(residuals.std(ddof=1))
    shapiro_result = stats.shapiro(residuals)
    t_result = stats.ttest_1samp(residuals, 0)
    runs = runs_test_around_median(residuals)
    turning_points = turning_points_test(residuals)
    dw = float(np.sum(np.diff(residuals) ** 2) / np.sum(residuals**2))
    return {
        "n": n,
        "mean": mean_value,
        "standard_deviation": standard_deviation,
        "min": float(residuals.min()),
        "max": float(residuals.max()),
        "shapiro_w": float(shapiro_result.statistic),
        "shapiro_p_value": float(shapiro_result.pvalue),
        "t_statistic_for_zero_mean": float(t_result.statistic),
        "t_p_value_for_zero_mean": float(t_result.pvalue),
        "durbin_watson": dw,
        "runs": runs,
        "turning_points": turning_points,
    }

def decompose_components(values: np.ndarray, years: np.ndarray, trend: np.ndarray) -> pd.DataFrame:
    raw_residual = values - trend
    cycle = pd.Series(raw_residual, index=years).rolling(5, center=True).mean().to_numpy()
    random_component = raw_residual - cycle
    return pd.DataFrame(
        {
            "year": years,
            "y": values,
            "trend": trend,
            "seasonal": np.zeros_like(values),
            "raw_residual": raw_residual,
            "cycle": cycle,
            "random": random_component,
        }
    )

def print_section(title: str) -> None:
    print("=" * 90)
    print(title)
    print("=" * 90)

def main() -> None:
    excel_path = ensure_excel_file(EXCEL_FILE)
    data = load_country_estimates(excel_path)
    time_series = build_time_series(data)
    dynamics = add_dynamics(time_series)

    years = time_series["year"].to_numpy()
    y = time_series["weighted_age_pct"].to_numpy()
    n = len(y)

    print_section("ИСХОДНЫЙ ВРЕМЕННОЙ РЯД")
    print("Показатель: взвешенная по населению 18+ страновая оценка распространённости")
    print("недостаточной физической активности среди взрослых, both sexes, %.")
    print(f"Длина ряда n = {n}; период = {years.min()}–{years.max()} гг.")
    print(f"Минимум = {y.min():.6f}; максимум = {y.max():.6f}; среднее = {y.mean():.6f}; s = {y.std(ddof=1):.6f}")
    print(time_series[["year", "weighted_age_pct", "weighted_crude_pct", "simple_country_mean_pct", "countries"]].round(6).to_string(index=False))

    print_section("КОЛИЧЕСТВЕННЫЕ ОЦЕНКИ ДИНАМИКИ")
    print(dynamics[["year", "weighted_age_pct", "chain_abs_change", "base_abs_change", "chain_growth_rate_pct", "base_growth_rate_pct"]].round(6).to_string(index=False))
    average_absolute_change = np.nanmean(dynamics["chain_abs_change"])
    average_growth_rate = (y[-1] / y[0]) ** (1 / (n - 1)) * 100
    print(f"Средний абсолютный прирост = {average_absolute_change:.6f} п.п. в год")
    print(f"Средний темп роста = {average_growth_rate:.6f}% в год")
    print(f"Общий прирост за период = {y[-1] - y[0]:.6f} п.п.")
    print(f"Общий темп прироста относительно 2000 г. = {(y[-1] / y[0] - 1) * 100:.6f}%")

    print_section("ПРОВЕРКА СТАЦИОНАРНОСТИ: СЕРИАЛЬНЫЕ АВТОКОРРЕЛЯЦИИ")
    acf_table = calculate_acf(y, MAX_ACF_LAG)
    print(acf_table.round(6).to_string(index=False))
    print(f"Границы 95%-го доверительного интервала: [{acf_table['lower_bound'].iloc[0]:.6f}; {acf_table['upper_bound'].iloc[0]:.6f}]")
    print(f"Статистика Дарбина–Уотсона для центрированного ряда = {durbin_watson_statistic(y):.6f}")

    print_section("ОПРЕДЕЛЕНИЕ НАЛИЧИЯ ТРЕНДА")
    halves_test = compare_halves_trend_test(y)
    print("Метод сравнения средних двух частей ряда:")
    for key, value in halves_test.items():
        print(f"{key}: {value:.6f}" if isinstance(value, float) else f"{key}: {value}")
    fs_test = foster_stuart_trend_test(y)
    print("\nМетод Фостера–Стюарта:")
    for key, value in fs_test.items():
        print(f"{key}: {value:.6f}" if isinstance(value, float) else f"{key}: {value}")

    print_section("АНОМАЛЬНЫЕ УРОВНИ: МЕТОД ИРВИНА")
    irwin_table = calculate_irwin(y, years)
    print(f"Используемое критическое значение λкр ≈ {IRWIN_CRITICAL_APPROX:.2f} для α = 0.05 и n около 20–30.")
    print(irwin_table.round(6).to_string(index=False))
    print(f"Максимальное λ = {irwin_table['lambda_irwin'].max():.6f}")
    print(f"Аномальные уровни обнаружены: {'да' if irwin_table['anomaly'].any() else 'нет'}")

    print_section("СГЛАЖИВАНИЕ СКОЛЬЗЯЩЕЙ СРЕДНЕЙ")
    for window in [3, 5, 7]:
        metrics = moving_average_errors(y, years, window)
        print(
            f"Окно {window}: доступных сглаженных уровней = {metrics['available_levels']}, "
            f"MAE = {metrics['mae']:.6f}, RMSE = {metrics['rmse']:.6f}"
        )

    print_section("ОЦЕНКА МОДЕЛЕЙ ТРЕНДА МЕТОДОМ НАИМЕНЬШИХ КВАДРАТОВ")
    models = fit_trend_models(y)
    for model_key, model in models.items():
        print(f"\n{model['name']} ({model_key})")
        print(f"coefficients = {np.array2string(model['coefficients'], precision=8, separator=', ')}")
        print(f"R^2 = {model['r_squared']:.9f}")
        print(f"R^2_adj = {model['adjusted_r_squared']:.9f}")
        print(f"RMSE = {model['rmse']:.9f}")
        print(f"MAE = {model['mae']:.9f}")

    selected_model = models["polynomial_2"]
    selected_fitted = selected_model["fitted"]
    selected_residuals = y - selected_fitted
    print_section("ВЫБРАННАЯ МОДЕЛЬ: ПОЛИНОМ 2-ГО ПОРЯДКА")
    a2, a1, a0 = selected_model["coefficients"]
    print(f"Модель: y_hat(t) = {a0:.6f} + {a1:.6f} * t + {a2:.6f} * t^2, где t = 1 для 2000 г.")
    print(f"R^2 = {selected_model['r_squared']:.9f}; RMSE = {selected_model['rmse']:.9f}; MAE = {selected_model['mae']:.9f}")

    print_section("ВЫДЕЛЕНИЕ КОМПОНЕНТ: ТРЕНД, СЕЗОННОСТЬ, ЦИКЛИЧЕСКАЯ И ОСТАТОЧНАЯ")
    components = decompose_components(y, years, selected_fitted)
    print("Сезонная составляющая принята равной 0, так как ряд годовой и не содержит внутригодовых наблюдений.")
    print(components.round(6).to_string(index=False))

    print_section("ОЦЕНКА ОСТАТОЧНОЙ КОМПОНЕНТЫ")
    diagnostics = residual_diagnostics(selected_residuals)
    print("Диагностика остатков выбранной трендовой модели y - y_hat:")
    for key, value in diagnostics.items():
        if isinstance(value, dict):
            print(key)
            for sub_key, sub_value in value.items():
                print(f"  {sub_key}: {sub_value:.6f}" if isinstance(sub_value, float) else f"  {sub_key}: {sub_value}")
        else:
            print(f"{key}: {value:.6f}" if isinstance(value, float) else f"{key}: {value}")

    random_component = components["random"].dropna().to_numpy()
    random_diagnostics = residual_diagnostics(random_component)
    print("\nДиагностика остаточной компоненты после выделения 5-летней циклической составляющей:")
    for key, value in random_diagnostics.items():
        if isinstance(value, dict):
            print(key)
            for sub_key, sub_value in value.items():
                print(f"  {sub_key}: {sub_value:.6f}" if isinstance(sub_value, float) else f"  {sub_key}: {sub_value}")
        else:
            print(f"{key}: {value:.6f}" if isinstance(value, float) else f"{key}: {value}")

if __name__ == "__main__":
    main()