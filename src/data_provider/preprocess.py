from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd
import torch


@dataclass
class SplitConfig:
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    val_start: Optional[str] = None
    val_end: Optional[str] = None


def _slice(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return df.loc[start:end].copy()

def preprocess_long_csv(
    data_path: str,
    output_dir: str,
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str,
    val_start: str | None = None,
    val_end: str | None = None,
    feature_cols: list[str] | None = None,
    target_feature: str = "Price",
    market_col: str = "Period",
    strip_district_suffix: bool = False,
    normalize: bool = True,
) -> dict:
    df = pd.read_csv(data_path)

    rename_map = {"date": "Date", market_col: "Market", "Arrivals": "Arrivals"}
    # Raw files carry both "Market" and market_col (Market_District); keep
    # market_col as the key so the rename doesn't create duplicate columns.
    if market_col != "Market" and market_col in df.columns and "Market" in df.columns:
        df = df.drop(columns=["Market"])
    df = df.rename(columns=rename_map)

    if "Modal Price" in df.columns:
        df = df.rename(columns={"Modal Price": "Price"})
    elif "Modal Pric" in df.columns:
        df = df.rename(columns={"Modal Pric": "Price"})
    elif "Modal" in df.columns:
        df = df.rename(columns={"Modal": "Price"})

    # long files (Date/Market/Price) are pivoted per market and feature;
    # wide files are used as is, with every column treated as a target
    is_long_format = "Market" in df.columns and "Price" in df.columns and "Date" in df.columns

    if is_long_format:
        if strip_district_suffix:
            df["Market"] = df["Market"].str.rsplit("_", n=1).str[0]

        if feature_cols is None:
            feature_cols = [
                 "Price",
            ]

        missing_features = [c for c in feature_cols if c not in df.columns]
        if missing_features:
            raise ValueError(
                f"feature_cols not found in data: {missing_features}. "
                f"Available columns: {list(df.columns)}"
            )

        if target_feature not in feature_cols:
            raise ValueError(f"target_feature '{target_feature}' must be included in feature_cols")

        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")

        has_flag = "Price_Flag" in df.columns

        agg_dict = {c: "mean" for c in feature_cols}
        if has_flag:
            agg_dict["Price_Flag"] = "max"
        df = df.groupby(["Date", "Market"], as_index=False).agg(agg_dict)
        df = df.sort_values(["Date", "Market"])

        wide = df.pivot(index="Date", columns="Market", values=feature_cols).sort_index()
        wide.columns = [f"{market}_{feature}" for feature, market in wide.columns]
        wide = wide[sorted(wide.columns)]

        target_columns = sorted([c for c in wide.columns if c.endswith(f"_{target_feature}")])
        if not target_columns:
            raise ValueError(f"No columns found ending in '_{target_feature}' after pivot.")

        print(f"Markets found: {df['Market'].nunique()}")
        print(f"Total wide columns: {len(wide.columns)} "
              f"({len(feature_cols)} features x {df['Market'].nunique()} markets)")
        print(f"Target (Price) columns: {len(target_columns)}")

        # observed-price mask from Price_Flag when available
        if has_flag:
            flag_wide = df.pivot(index="Date", columns="Market", values="Price_Flag").sort_index()
            flag_wide = flag_wide.sort_index(axis=1)
            # flag_wide only covers the "Price" feature; broadcast it across
            # every feature column for that market so shapes match `wide`.
            real_mask = pd.DataFrame(index=wide.index, columns=wide.columns, dtype=bool)
            for col in wide.columns:
                market = col.rsplit("_", 1)[0]
                real_mask[col] = (flag_wide[market] == False) if market in flag_wide.columns else ~wide[col].isna()
        else:
            real_mask = ~wide.isna()
    else:
        # wide format: feature_cols, target_feature and market_col are ignored
        date_candidates = ["Date", "date", "DATE", "timestamp", "Timestamp", "datetime", "Datetime", "time", "Time"]
        date_col = next((c for c in date_candidates if c in df.columns), None)

        if date_col is not None:
            df["Date"] = pd.to_datetime(df[date_col], dayfirst=True, format="mixed")
            wide_feature_cols = [c for c in df.columns if c not in (date_col, "Date")]
            wide = df.set_index("Date")[wide_feature_cols].sort_index()
        else:
            dates = pd.date_range("2000-01-01", periods=len(df), freq="D")
            df["Date"] = dates
            wide_feature_cols = [c for c in df.columns if c != "Date"]
            wide = df.set_index("Date")[wide_feature_cols]

        for col in wide.columns:
            wide[col] = pd.to_numeric(wide[col], errors="coerce")

        real_mask = ~wide.isna()
        target_columns = wide.columns.astype(str).tolist()
        feature_cols = target_columns

    # Impute missing values
    wide = wide.ffill().bfill()
    wide = wide.interpolate(method="linear", limit_direction="both")
    if wide.isna().sum().sum() > 0:
        wide = wide.fillna(wide.mean())

    if wide.isna().sum().sum() != 0:
        raise ValueError("Found NaNs after imputation; data cleaning failed.")

    # log1p only when normalize is set
    if normalize:
        wide = np.log1p(wide)

    train = _slice(wide, train_start, train_end)
    test = _slice(wide, test_start, test_end)
    val = _slice(wide, val_start, val_end) if (val_start and val_end) else None

    # fall back to a 70/10/20 ratio split when the date ranges don't overlap the data
    if len(train) == 0 or len(test) == 0:
        n = len(wide)
        n_train = int(n * 0.7)
        n_val = int(n * 0.1)
        train = wide.iloc[:n_train].copy()
        val = wide.iloc[n_train:n_train + n_val].copy()
        test = wide.iloc[n_train + n_val:].copy()

        train_start = str(train.index[0])[:10]
        train_end = str(train.index[-1])[:10]
        val_start = str(val.index[0])[:10]
        val_end = str(val.index[-1])[:10]
        test_start = str(test.index[0])[:10]
        test_end = str(test.index[-1])[:10]
        has_val = True
    else:
        has_val = val is not None and len(val) > 0

    if len(train) == 0:
        raise ValueError("Training split is empty.")
    if len(test) == 0:
        raise ValueError("Test split is empty.")

    means = pd.Series(0.0, index=train.columns)
    stds = pd.Series(1.0, index=train.columns)

    def _scale(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.copy()

    train_scaled = _scale(train)
    test_scaled = _scale(test)
    val_scaled = _scale(val) if val is not None else None

    os.makedirs(output_dir, exist_ok=True)

    torch.save(torch.tensor(train_scaled.to_numpy(dtype=np.float32)), os.path.join(output_dir, "x_train.pt"))
    torch.save(torch.tensor(test_scaled.to_numpy(dtype=np.float32)), os.path.join(output_dir, "x_test.pt"))
    if val_scaled is not None:
        torch.save(torch.tensor(val_scaled.to_numpy(dtype=np.float32)), os.path.join(output_dir, "x_val.pt"))

    wide_scaled = _scale(wide)
    torch.save(torch.tensor(wide_scaled.to_numpy(dtype=np.float32)), os.path.join(output_dir, "x_full.pt"))
    torch.save(torch.tensor(real_mask.to_numpy(dtype=bool)), os.path.join(output_dir, "real_mask_full.pt"))

    target_idx = [wide.columns.get_loc(c) for c in target_columns]
    torch.save(torch.tensor(train_scaled.iloc[:, target_idx].to_numpy(dtype=np.float32)),
               os.path.join(output_dir, "y_train.pt"))
    torch.save(torch.tensor(test_scaled.iloc[:, target_idx].to_numpy(dtype=np.float32)),
               os.path.join(output_dir, "y_test.pt"))
    if val_scaled is not None:
        torch.save(torch.tensor(val_scaled.iloc[:, target_idx].to_numpy(dtype=np.float32)),
                   os.path.join(output_dir, "y_val.pt"))
    torch.save(torch.tensor(wide_scaled.iloc[:, target_idx].to_numpy(dtype=np.float32)),
               os.path.join(output_dir, "y_full.pt"))

    with open(os.path.join(output_dir, "scalers.pkl"), "wb") as handle:
        pickle.dump({column: (float(means[column]), float(stds[column])) for column in wide.columns}, handle)

    with open(os.path.join(output_dir, "column_names.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(wide.columns.astype(str).tolist()))

    with open(os.path.join(output_dir, "target_columns.txt"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(target_columns))

    train.index.to_frame(index=False).to_csv(os.path.join(output_dir, "train_dates.csv"), index=False)
    test.index.to_frame(index=False).to_csv(os.path.join(output_dir, "test_dates.csv"), index=False)
    if val_scaled is not None:
        val.index.to_frame(index=False).to_csv(os.path.join(output_dir, "val_dates.csv"), index=False)

    wide.index.to_frame(index=False).to_csv(os.path.join(output_dir, "full_dates.csv"), index=False)

    manifest = {
        "source_path": os.path.abspath(data_path),
        "output_dir": os.path.abspath(output_dir),
        "all_columns": wide.columns.astype(str).tolist(),
        "target_columns": target_columns,
        "n_targets": len(target_columns),
        "n_total_features": len(wide.columns),
        "feature_cols_per_market": feature_cols,
        "is_long_format": is_long_format,
        "transform": "log1p only (no z-score)" if normalize else "none",
        "split": asdict(SplitConfig(train_start, train_end, test_start, test_end, val_start, val_end)),
        "has_validation": has_val,
        "normalized": bool(normalize),
        "num_train_rows": int(len(train)),
        "num_val_rows": int(len(val)) if val is not None else 0,
        "num_test_rows": int(len(test)),
    }
    with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    return manifest


