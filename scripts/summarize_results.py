import os
import json
import pandas as pd

def summarize_sweep(results_dir):
    records = []
    if not os.path.exists(results_dir):
        print(f"Results directory {results_dir} not found.")
        return

    for root, dirs, files in os.walk(results_dir):
        if "run_config.json" in files and "results.csv" in files:
            config_path = os.path.join(root, "run_config.json")
            results_path = os.path.join(root, "results.csv")

            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    config = json.load(f)

                df_res = pd.read_csv(results_path)

                # Get overall performance (multivariate or pooled macro)
                # In multivariate, scope is "multivariate". In univariate, scope might be "pooled" or "macro".
                if "scope" in df_res.columns:
                    overall = df_res[df_res["scope"].isin(["multivariate", "pooled", "macro"])]
                    if not overall.empty:
                        res_row = overall.iloc[0]
                    else:
                        res_row = df_res.iloc[0]
                else:
                    res_row = df_res.iloc[0]

                data_path = config.get("data_path", "")
                records.append({
                    "Crop": os.path.basename(os.path.dirname(data_path)),
                    "Dataset": os.path.splitext(os.path.basename(data_path))[0],
                    "Model": config.get("model", "unknown"),
                    "Horizon": config.get("pred_len", "unknown"),
                    "MSE": res_row.get("MSE", None),
                    "RMSE": res_row.get("RMSE", None),
                    "R2": res_row.get("R2", None),
                    "R2_market": res_row.get("R2_market", None),
                    "MAPE": res_row.get("MAPE", None),
                    "COV": res_row.get("COV", None),
                    "MASE": res_row.get("MASE", None),
                    "Setting": config.get("setting", ""),
                    "Loss": config.get("loss", ""),
                    "Training": config.get("training_method", "")
                })
            except Exception as e:
                print(f"Failed to process {root}: {e}")

    if records:
        df = pd.DataFrame(records)
        cols = ["Crop", "Dataset", "Model", "Horizon", "MSE", "RMSE", "R2", "R2_market", "MAPE", "COV", "MASE", "Setting", "Loss", "Training"]
        # Ensure only existing columns are reordered
        df = df[[c for c in cols if c in df.columns]]
        df = df.sort_values(["Crop", "Dataset", "Model", "Horizon", "Loss"]).reset_index(drop=True)
        out_path = os.path.join(results_dir, "sweep_summary.csv")
        df.to_csv(out_path, index=False)
        print(f"\n=====================================================")
        print(f"Sweep Summary Table Saved to {out_path}")
        print(f"=====================================================\n")
        print(df.to_markdown(index=False))
    else:
        print("No results found to summarize.")

if __name__ == "__main__":
    import sys
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "results/sweep"
    summarize_sweep(results_dir)
