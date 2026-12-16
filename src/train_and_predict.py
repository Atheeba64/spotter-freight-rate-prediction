from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def haversine_miles(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> np.ndarray:
    r = 3958.8
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def build_city_lookup(train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    combined = pd.concat(
        [
            train_df[["pickup", "pickup_lat", "pickup_lon"]].rename(
                columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
            ),
            train_df[["delivery", "delivery_lat", "delivery_lon"]].rename(
                columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
            ),
            val_df[["pickup", "pickup_lat", "pickup_lon"]].rename(
                columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
            ),
            val_df[["delivery", "delivery_lat", "delivery_lon"]].rename(
                columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
            ),
        ],
        ignore_index=True,
    )
    coords = combined.groupby("city")[["lat", "lon"]].median()
    return {city: (row["lat"], row["lon"]) for city, row in coords.iterrows()}


def engineer_features(
    df: pd.DataFrame,
    equip_weight_medians: dict[str, float],
    city_coords: dict[str, tuple[float, float]],
    daily_stats: pd.DataFrame | None = None,
) -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime(out["date"])

    out["dow"] = dt.dt.dayofweek
    out["day"] = dt.dt.day
    out["month"] = dt.dt.month
    out["doy"] = dt.dt.dayofyear
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    out["is_month_end"] = dt.dt.is_month_end.astype(int)
    out["sin_doy"] = np.sin(2 * np.pi * out["doy"] / 365.25)
    out["cos_doy"] = np.cos(2 * np.pi * out["doy"] / 365.25)
    out["sin_dow"] = np.sin(2 * np.pi * out["dow"] / 7.0)
    out["cos_dow"] = np.cos(2 * np.pi * out["dow"] / 7.0)

    if "pickup_lat" not in out.columns:
        out["pickup_lat"] = out["pickup"].map(lambda c: city_coords[c][0])
        out["pickup_lon"] = out["pickup"].map(lambda c: city_coords[c][1])
        out["delivery_lat"] = out["delivery"].map(lambda c: city_coords[c][0])
        out["delivery_lon"] = out["delivery"].map(lambda c: city_coords[c][1])

    out["hav_dist"] = haversine_miles(
        out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"]
    )
    out["circuity_ratio"] = out["distance"] / np.maximum(out["hav_dist"], 1.0)
    out["log_distance"] = np.log1p(out["distance"])
    out["inv_distance"] = 1.0 / np.maximum(out["distance"], 1.0)
    out["delta_lat"] = out["delivery_lat"] - out["pickup_lat"]
    out["delta_lon"] = out["delivery_lon"] - out["pickup_lon"]
    out["bearing"] = np.arctan2(out["delta_lon"], out["delta_lat"])

    out["is_neg_weight"] = (out["weight"] < 0).astype(int)
    out["weight_clean"] = out["weight"].abs()
    out["is_missing_weight"] = out["weight_clean"].isna().astype(int)
    out["weight_clean"] = out["weight_clean"].fillna(out["equipment"].map(equip_weight_medians))
    out["weight_kips"] = out["weight_clean"] / 1000.0
    out["ton_miles"] = out["weight_kips"] * out["distance"]

    out["equipment_cat"] = out["equipment"].astype("category").cat.codes

    if "market_index" in out.columns and "quote_signal" in out.columns:
        if daily_stats is not None:
            out = out.merge(daily_stats, on="date", how="left")
            out["market_index_clean"] = out["market_index"].fillna(out["daily_mi_mean"])
        else:
            out["market_index_clean"] = out["market_index"].fillna(out["market_index"].median())
            out["daily_mi_mean"] = out["market_index_clean"]
            out["daily_qs_mean"] = out["quote_signal"]

        out["qs_x_mi"] = out["quote_signal"] * out["market_index_clean"]
        out["qs_div_mi"] = out["quote_signal"] / np.maximum(out["market_index_clean"], 0.1)
        out["qs_rel_daily"] = out["quote_signal"] - out["daily_qs_mean"]
        out["mi_rel_daily"] = out["market_index_clean"] - out["daily_mi_mean"]

    return out


def compute_daily_market_stats(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("date", as_index=False)
        .agg(
            daily_mi_mean=("market_index", "mean"),
            daily_mi_std=("market_index", "std"),
            daily_qs_mean=("quote_signal", "mean"),
            daily_load_vol=("load_id", "count"),
        )
        .fillna({"daily_mi_std": 0.025})
    )


def main() -> None:
    data_dir = Path("data")
    train_raw = pd.read_csv(data_dir / "train_test.csv")
    val_raw = pd.read_csv(data_dir / "validation.csv")
    dec_raw = pd.read_csv(data_dir / "december_chart_inputs.csv")
    template = pd.read_csv(data_dir / "validation_predictions_template.csv")

    equip_medians = (
        train_raw.assign(w_abs=train_raw["weight"].abs())
        .groupby("equipment")["w_abs"]
        .median()
        .to_dict()
    )
    city_coords = build_city_lookup(train_raw, val_raw)
    all_daily_stats = compute_daily_market_stats(pd.concat([train_raw, val_raw], ignore_index=True))

    train_feat = engineer_features(train_raw, equip_medians, city_coords, all_daily_stats)
    val_feat = engineer_features(val_raw, equip_medians, city_coords, all_daily_stats)
    dec_feat = engineer_features(dec_raw, equip_medians, city_coords, None)

    train_feat["rpm"] = train_feat["posted_rate"] / train_feat["distance"]

    full_features = [
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
        "distance", "log_distance", "inv_distance", "hav_dist", "circuity_ratio",
        "delta_lat", "delta_lon", "bearing",
        "equipment_cat", "weight_clean", "weight_kips", "ton_miles",
        "is_neg_weight", "is_missing_weight",
        "dow", "day", "month", "doy", "is_weekend", "is_month_end",
        "sin_doy", "cos_doy", "sin_dow", "cos_dow",
        "market_index_clean", "quote_signal", "qs_x_mi", "qs_div_mi",
        "daily_mi_mean", "daily_mi_std", "daily_qs_mean", "daily_load_vol",
        "qs_rel_daily", "mi_rel_daily",
    ]

    split_mask = train_feat["date"] < "2025-09-01"
    X_tr, y_tr = train_feat.loc[split_mask, full_features], train_feat.loc[split_mask, "rpm"]
    X_va, y_va = train_feat.loc[~split_mask, full_features], train_feat.loc[~split_mask, "rpm"]
    dist_va = train_feat.loc[~split_mask, "distance"].values
    rate_va = train_feat.loc[~split_mask, "posted_rate"].values

    m_mae = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=600, learning_rate=0.04,
        max_leaf_nodes=63, min_samples_leaf=30, l2_regularization=2.0, random_state=42
    )
    m_mse = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=600, learning_rate=0.04,
        max_leaf_nodes=63, min_samples_leaf=30, l2_regularization=5.0, random_state=102
    )

    m_mae.fit(X_tr, y_tr)
    m_mse.fit(X_tr, y_tr)

    pred_rpm_va = 0.65 * m_mae.predict(X_va) + 0.35 * m_mse.predict(X_va)
    pred_rate_va = pred_rpm_va * dist_va
    rmse = root_mean_squared_error(rate_va, pred_rate_va)
    mae = mean_absolute_error(rate_va, pred_rate_va)
    mape = np.mean(np.abs((rate_va - pred_rate_va) / rate_va)) * 100
    print(f"Temporal Holdout (Sep-Oct 2025) -> RMSE: ${rmse:.2f} | MAE: ${mae:.2f} | MAPE: {mape:.2f}%")

    X_full, y_full = train_feat[full_features], train_feat["rpm"]
    m_mae.fit(X_full, y_full)
    m_mse.fit(X_full, y_full)

    val_rpm = 0.65 * m_mae.predict(val_feat[full_features]) + 0.35 * m_mse.predict(val_feat[full_features])
    val_preds = np.clip(val_rpm * val_feat["distance"].values, 25.0, None)

    sub = template[["load_id"]].merge(
        pd.DataFrame({"load_id": val_feat["load_id"], "predicted_rate": np.round(val_preds, 2)}),
        on="load_id",
        how="left",
    )
    sub.to_csv("validation_predictions.csv", index=False)
    print("Saved validation_predictions.csv successfully.")

    core_features = [
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
        "distance", "log_distance", "inv_distance", "hav_dist", "circuity_ratio",
        "delta_lat", "delta_lon", "bearing",
        "equipment_cat", "weight_clean", "weight_kips", "ton_miles",
        "dow", "day", "is_weekend", "is_month_end", "sin_dow", "cos_dow",
    ]
    dec_model = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=500, learning_rate=0.04,
        max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=5.0, random_state=42
    )
    dec_model.fit(train_feat[core_features], y_full)

    dec_val_daily = val_feat[val_feat["month"] == 12].groupby("date")[["market_index_clean", "quote_signal"]].mean()
    dec_core_rate = dec_model.predict(dec_feat[core_features]) * dec_feat["distance"].values

    dec_mi_series = dec_feat["date"].map(dec_val_daily["market_index_clean"]).fillna(1.0)
    train_mi_mean = train_feat["market_index_clean"].mean()
    dec_adjusted_rate = dec_core_rate * (0.5 + 0.5 * (dec_mi_series / train_mi_mean))

    dec_out = dec_raw.copy()
    dec_out["predicted_rate"] = np.round(dec_adjusted_rate, 2)
    dec_out.to_csv(data_dir / "december_chart_inputs.csv", index=False)
    print("Updated data/december_chart_inputs.csv successfully.")


if __name__ == "__main__":
    main()
