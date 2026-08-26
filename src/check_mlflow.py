import mlflow
import pandas as pd


experiments = mlflow.search_experiments()

print("Experiments found:\n")

for experiment in experiments:

    print("Experiment ID:", experiment.experiment_id)
    print("Experiment Name:", experiment.name)

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id]
    )

    print("\nExperiment Runs:")

    if runs.empty:
        print("No runs found.")

    else:
        columns_to_show = [
            "run_id",
            "status",
            "params.model_type",
            "metrics.mae",
            "metrics.r2_score"
        ]

        # Keep only columns that exist
        available_columns = [
            column
            for column in columns_to_show
            if column in runs.columns
        ]

        print(
            runs[available_columns]
            .to_string(index=False)
        )

    print("\n" + "=" * 70 + "\n")