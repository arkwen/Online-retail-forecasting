import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

def clean_data(df_raw: pd.DataFrame) -> pd.DataFrame: # из ДЗ №1
    """Очистка от отмен, неположительных цен и количеств, расчет выручки, заполнение пропусков в описании и ID."""
    df_clean = df_raw.copy()
    df_clean['StockCode'] = df_clean['StockCode'].astype(str)
    df_clean = df_clean[
        (~df_clean['InvoiceNo'].astype(str).str.startswith('C')) &
        (df_clean['Quantity'] > 0) &
        (df_clean['UnitPrice'] > 0)
    ].copy()
    df_clean['Revenue'] = df_clean['Quantity'] * df_clean['UnitPrice']
    df_clean['CustomerID'] = df_clean['CustomerID'].fillna(-1)
    df_clean['Description'] = df_clean['Description'].fillna('No description')

    return df_clean

 
def build_aggregations(df_clean: pd.DataFrame, stock_code: str, metric: str = 'Revenue') -> dict: # из ДЗ №1
    """Агрегация продаж выбранного товара по дням, неделям и месяцам."""
    item_df = df_clean[df_clean['StockCode'] == stock_code].copy()
    item_df = item_df.set_index('InvoiceDate').sort_index()

    return {
        'daily': item_df[metric].resample('D').sum(),
        'weekly': item_df[metric].resample('W').sum(),
        'monthly': item_df[metric].resample('ME').sum()
    }

def temporal_train_test_split(series: pd.Series, test_size: int) -> tuple[pd.Series, pd.Series]:
    """Временное (во избежание утечки данных) разделение ряда на обучающую и тестовую."""
    s = series.sort_index()
    train = s.iloc[:-test_size].copy()
    test = s.iloc[-test_size:].copy()
    return train, test


def calculate_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    y_train: pd.Series | np.ndarray,
    m: int = 1
) -> dict:
    """Расчет метрик качества прогноза (MAE, RMSE, WAPE, MASE, ME)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    y_tr = np.asarray(y_train, dtype=float)

    mae = np.mean(np.abs(y_t - y_p))
    rmse = np.sqrt(np.mean((y_t - y_p) ** 2))
    me = np.mean(y_t - y_p)

    denom_wape = np.sum(np.abs(y_t))
    wape = (np.sum(np.abs(y_t - y_p)) / denom_wape * 100.0) if denom_wape != 0 else np.nan

    if len(y_tr) > m:
        naive_scale = np.mean(np.abs(y_tr[m:] - y_tr[:-m]))
    else:
        naive_scale = np.mean(np.abs(np.diff(y_tr)))
    mase = mae / naive_scale if naive_scale != 0 else np.nan

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "WAPE (%)": round(wape, 2),
        "MASE": round(mase, 3),
        "ME": round(me, 2)
    }


def forecast_naive(train: pd.Series, horizon: int, seasonal_period: int = 1) -> np.ndarray:
    """Наивный или сезонно-наивный прогноз."""
    if seasonal_period > 1 and len(train) >= seasonal_period:
        last_season = train.iloc[-seasonal_period:].values
        reps = int(np.ceil(horizon / seasonal_period))
        preds = np.tile(last_season, reps)[:horizon]
    else:
        preds = np.full(horizon, train.iloc[-1], dtype=float)
    return np.clip(preds, 0, None)


def forecast_ets(train: pd.Series, horizon: int, seasonal_period: int | None = None) -> np.ndarray:
    """Экспоненциальное сглаживание: Holt-Winters или Holt в зависимости от наличия сезонности."""
    if seasonal_period is not None and len(train) >= 2 * seasonal_period:
        model = ExponentialSmoothing(
            train,
            trend="add",
            seasonal="add",
            seasonal_periods=seasonal_period,
            initialization_method="estimated"
        )
    else:
        model = ExponentialSmoothing(
            train,
            trend="add",
            seasonal=None,
            initialization_method="estimated"
        )
    fitted = model.fit(optimized=True)
    preds = fitted.forecast(horizon).values
    return np.clip(preds, 0, None)


def forecast_sarima(
    train: pd.Series,
    horizon: int,
    order: tuple[int, int, int] = (1, 0, 1),
    seasonal_order: tuple[int, int, int, int] = (0, 0, 0, 0)
) -> np.ndarray:
    """Прогнозирование моделью ARIMA/SARIMA."""
    model = SARIMAX(
        train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    fitted = model.fit(disp=False)
    preds = fitted.forecast(steps=horizon).values
    return np.clip(preds, 0, None)


def _make_features_for_row(history: pd.Series, target_date: pd.Timestamp, freq: str) -> dict:
    """Генерация признаков для одного шага."""
    feats = {}

    if freq == "daily":
        lags = [1, 2, 3, 7, 14, 21]
        windows = [7, 14, 28]
        feats["dayofweek"] = target_date.dayofweek
        feats["day"] = target_date.day
        feats["month"] = target_date.month
        feats["is_weekend"] = int(target_date.dayofweek >= 5)
    elif freq == "weekly":
        lags = [1, 2, 3, 4, 8]
        windows = [4, 8]
        feats["month"] = target_date.month
        feats["weekofyear"] = int(target_date.isocalendar().week)
    else:
        lags = [1, 2, 3]
        windows = [2, 3]
        feats["month"] = target_date.month

    vals = history.values
    n = len(vals)
    for lag in lags:
        feats[f"lag_{lag}"] = vals[-lag] if n >= lag else np.nan

    for w in windows:
        if n >= w:
            window_vals = vals[-w:]
            feats[f"roll_mean_{w}"] = float(np.mean(window_vals))
            feats[f"roll_std_{w}"] = float(np.std(window_vals))
        else:
            feats[f"roll_mean_{w}"] = np.nan
            feats[f"roll_std_{w}"] = np.nan

    return feats


def forecast_boosting(
    train: pd.Series,
    future_index: pd.DatetimeIndex,
    freq: str,
    random_state: int = 42
) -> np.ndarray:
    """Рекурсивное прогнозирование на h шагов вперед с помощью градиентного бустинга."""
    max_lookback = 28 if freq == "daily" else (8 if freq == "weekly" else 3)

    rows = []
    targets = []
    for i in range(max_lookback, len(train)):
        hist = train.iloc[:i]
        target_date = train.index[i]
        rows.append(_make_features_for_row(hist, target_date, freq))
        targets.append(train.iloc[i])

    X_train = pd.DataFrame(rows)
    y_train = np.array(targets, dtype=float)

    model = GradientBoostingRegressor(
        n_estimators=100 if freq != "monthly" else 50,
        learning_rate=0.05,
        max_depth=3 if freq != "monthly" else 2,
        random_state=random_state
    )
    model.fit(X_train, y_train)

    # Рекурсивный прогноз: на каждом шаге добавляем предсказание в историю
    history = train.copy()
    preds = []
    for next_date in future_index:
        x_next = pd.DataFrame([_make_features_for_row(history, next_date, freq)])
        y_hat = float(np.clip(model.predict(x_next)[0], 0, None))
        preds.append(y_hat)
        history.loc[next_date] = y_hat

    return np.array(preds, dtype=float)


def run_experiments_for_freq(
    series: pd.Series,
    freq_name: str,
    horizons: list[int],
    seasonal_period: int = 1,
    sarima_order: tuple[int, int, int] = (1, 0, 1),
    sarima_seasonal_order: tuple[int, int, int, int] = (0, 0, 0, 0)
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict[str, pd.Series]]:
    """Единый пайплайн обучения моделей, построения прогнозов и расчета метрик для всех горизонтов."""
    max_h = max(horizons)
    train, test = temporal_train_test_split(series, test_size=max_h)

    ets_period = seasonal_period if seasonal_period > 1 else None

    full_preds = {
        "Naive/SeasonalNaive": pd.Series(
            forecast_naive(train, max_h, seasonal_period=seasonal_period), index=test.index
        ),
        "Exp. smoothing": pd.Series(
            forecast_ets(train, max_h, seasonal_period=ets_period), index=test.index
        ),
        "ARIMA/SARIMA": pd.Series(
            forecast_sarima(train, max_h, order=sarima_order, seasonal_order=sarima_seasonal_order),
            index=test.index
        ),
        "GradientBoosting": pd.Series(
            forecast_boosting(train, test.index, freq=freq_name), index=test.index
        )
    }

    records = []
    for model_name, pred_series in full_preds.items():
        for h in horizons:
            y_true_h = test.iloc[:h]
            y_pred_h = pred_series.iloc[:h]
            m_dict = calculate_metrics(y_true_h, y_pred_h, train, m=seasonal_period)
            records.append({
                "Частота": freq_name,
                "Модель": model_name,
                "Горизонт": h,
                **m_dict
            })

    results_df = pd.DataFrame(records)
    return results_df, train, test, full_preds


def plot_forecasts(
    train: pd.Series,
    test: pd.Series,
    preds_dict: dict[str, pd.Series],
    title: str,
    ylabel: str = "Выручка",
    tail_train: int | None = None
) -> None:
    """График фактических значений и прогнозов всех моделей."""
    train_plot = train.iloc[-tail_train:] if tail_train is not None else train

    plt.figure(figsize=(15, 5.5))
    plt.plot(train_plot.index, train_plot.values, label="Train (факт)", color="gray", alpha=0.6)
    plt.plot(test.index, test.values, label="Test (факт)", color="black", linewidth=2.2, marker="o", markersize=4)

    colors = ["steelblue", "darkorange", "forestgreen", "crimson"]
    for (model_name, pred_series), color in zip(preds_dict.items(), colors):
        plt.plot(
            pred_series.index,
            pred_series.values,
            label=model_name,
            linestyle="--",
            linewidth=1.8,
            color=color
        )

    plt.axvline(test.index[0], color="black", linestyle=":", alpha=0.7, label="Граница train/test")
    plt.title(title)
    plt.xlabel("Дата")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_horizon_comparison(results_df: pd.DataFrame, metric: str = "WAPE (%)") -> None:
    """Графики изменения выбранной метрики качества при увеличении горизонта прогнозирования."""
    freqs = results_df["Частота"].unique()
    fig, axes = plt.subplots(1, len(freqs), figsize=(18, 4.8))
    if len(freqs) == 1:
        axes = [axes]

    for ax, freq in zip(axes, freqs):
        sub = results_df[results_df["Частота"] == freq]
        for model_name, grp in sub.groupby("Модель"):
            grp = grp.sort_values("Горизонт")
            ax.plot(grp["Горизонт"], grp[metric], marker="o", linewidth=2, label=model_name)
        ax.set_title(f"{freq}: {metric} от горизонта")
        ax.set_xlabel("Горизонт прогнозирования (шагов)")
        ax.set_ylabel(metric)
        ax.set_xticks(sorted(sub["Горизонт"].unique()))
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()