
# ============================================================
# WOUND-AREA PROGRESSION PREDICTION USING GPR
# ============================================================


# ============================================================
# IMPORTING REQUIRED LIBRARIES
# ============================================================

import re
import warnings
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel,
    Matern,
    WhiteKernel
)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", None)


# ============================================================
# PROGRAM CONFIGURATION
# ============================================================

CSV_FILE = "wound_healing_dataset_.csv"

OUTPUT_FOLDER = "Wound_GPR_Results"
FIGURE_FOLDER = "figures"

FORECAST_DAYS = [7, 14, 30]

RANDOM_STATE = 42
N_RESTARTS = 5
CONFIDENCE_LEVEL = 1.96


# ============================================================
# DISPLAY SECTION HEADINGS
# ============================================================

def print_section(title):

    print("\n")
    print("=" * 105)
    print(title.center(105))
    print("=" * 105)


# ============================================================
# NATURAL WOUND ID SORTING
# ============================================================

def wound_sort_key(wound_id):

    text = str(wound_id)
    numbers = re.findall(r"\d+", text)

    if numbers:
        return (0, int(numbers[0]), text)

    return (1, text)


def sort_wound_table(dataframe, time_column="Time (day)"):

    result = dataframe.copy()

    if "Wound ID" not in result.columns:
        return result

    result["_sort_key"] = result["Wound ID"].apply(
        wound_sort_key
    )

    sort_columns = ["_sort_key"]

    if time_column in result.columns:
        sort_columns.append(time_column)

    result = result.sort_values(
        by=sort_columns,
        ascending=True
    )

    return (
        result.drop(columns=["_sort_key"])
        .reset_index(drop=True)
    )


# ============================================================
# FORMATTED TABLE DISPLAY WITH TWO-LINE HEADERS
# ============================================================

def format_value(value):

    if pd.isna(value):
        return ""

    if isinstance(value, (float, np.floating)):
        return f"{value:.4f}"

    if isinstance(value, (int, np.integer)):
        return str(value)

    if isinstance(value, (bool, np.bool_)):
        return "Yes" if value else "No"

    return str(value)


def display_table(title, dataframe, header_width=12):

    print("\n")
    print("=" * 105)
    print(title.center(105))
    print("=" * 105)

    if dataframe.empty:
        print("No records available.")
        return

    table = dataframe.copy()

    # Ensure natural Wound ID order.
    table = sort_wound_table(table)

    columns = list(table.columns)

    # Split column headers into exactly three lines when needed.
    headers = []

    for column in columns:

        words = str(column).split()

        if len(words) <= 3:
            header_lines = words
        else:
            header_lines = [
                words[0],
                " ".join(words[1:-1]),
                words[-1]
            ]

        while len(header_lines) < 3:
            header_lines.append("")

        headers.append(header_lines[:3])

    # Convert data values into readable strings.
    rows = []

    for _, row in table.iterrows():

        rows.append([
            format_value(row[column])
            for column in columns
        ])

    # Determine appropriate column widths.
    widths = []

    for index in range(len(columns)):

        header_max = max(
            len(line) for line in headers[index]
        )

        value_max = max(
            [len(row[index]) for row in rows] or [0]
        )

        widths.append(
            max(header_max, value_max, 8)
        )

    # Construct horizontal table borders.
    border = "+" + "+".join(
        "-" * (width + 2)
        for width in widths
    ) + "+"

    print(border)

    # Display exactly three header lines.
    for line_index in range(3):

        line = "|"

        for index, header in enumerate(headers):

            text = header[line_index]

            line += " " + text.center(widths[index]) + " |"

        print(line)

    print(border)

    # Display table values.
    for row in rows:

        line = "|"

        for index, value in enumerate(row):

            line += " " + value.ljust(widths[index]) + " |"

        print(line)

    print(border)
    print(f"Total records: {len(table)}")


# ============================================================
# DATASET LOCATION AND FILE ACCESS
# ============================================================

def locate_dataset():

    script_folder = Path(__file__).resolve().parent

    possible_locations = [
        script_folder / CSV_FILE,
        Path.cwd() / CSV_FILE,
        Path.home() / "Downloads" / CSV_FILE
    ]

    for path in possible_locations:

        if path.exists():
            return path

    raise FileNotFoundError(
        f"\nCannot find {CSV_FILE}.\n"
        "Place the CSV file in the same folder as this Python script."
    )


def create_output_folders():

    script_folder = Path(__file__).resolve().parent

    output_path = script_folder / OUTPUT_FOLDER
    figure_path = output_path / FIGURE_FOLDER

    output_path.mkdir(parents=True, exist_ok=True)
    figure_path.mkdir(parents=True, exist_ok=True)

    return output_path, figure_path


# ============================================================
# DATASET LOADING AND VALIDATION
# ============================================================

def load_and_validate_dataset(csv_path):

    data = pd.read_csv(csv_path)

    required_columns = [
        "Wound ID",
        "Time (day)",
        "Length (cm)",
        "Width (cm)",
        "Area (cm²)"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing columns: " + ", ".join(missing_columns)
        )

    data = data[required_columns].copy()

    data["Wound ID"] = (
        data["Wound ID"]
        .astype(str)
        .str.strip()
    )

    numeric_columns = [
        "Time (day)",
        "Length (cm)",
        "Width (cm)",
        "Area (cm²)"
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    # CHECK FOR MISSING OR INVALID VALUES

    missing_rows = data[data.isnull().any(axis=1)]

    if not missing_rows.empty:

        print("\nROWS WITH MISSING OR INVALID VALUES:")
        print(missing_rows.to_string(index=False))

        raise ValueError(
            "Missing or non-numeric values were found. "
            "Check the rows displayed above."
        )

    # CHECK TIME VALUES
    # Day 0 is allowed because it can be the first observation.

    invalid_time = data[data["Time (day)"] < 0]

    if not invalid_time.empty:

        print("\nROWS WITH NEGATIVE TIME VALUES:")
        print(invalid_time.to_string(index=False))

        raise ValueError(
            "Negative Time (day) values were found."
        )

    # CHECK WOUND MEASUREMENTS
    # Length, Width, and Area must be greater than zero.

    measurement_columns = [
        "Length (cm)",
        "Width (cm)",
        "Area (cm²)"
    ]

    invalid_measurements = data[
        (data[measurement_columns] <= 0).any(axis=1)
    ]

    if not invalid_measurements.empty:

        print("\nROWS WITH ZERO OR NEGATIVE MEASUREMENTS:")
        print(invalid_measurements.to_string(index=False))

        raise ValueError(
            "Zero or negative wound measurements were found. "
            "Review the rows displayed above."
        )

    # CHECK DUPLICATE OBSERVATIONS

    duplicates = data[
        data.duplicated(
            subset=["Wound ID", "Time (day)"],
            keep=False
        )
    ]

    if not duplicates.empty:

        print("\nDUPLICATE OBSERVATIONS:")
        print(duplicates.to_string(index=False))

        raise ValueError(
            "Duplicate Wound ID and Time (day) combinations found."
        )

    return sort_wound_table(data)


# ============================================================
# WOUND-AREA NORMALIZATION AND TIME PREPARATION
# ============================================================

def prepare_wound_data(data):

    prepared = data.copy()

    prepared["Baseline Area (cm²)"] = (
        prepared.groupby("Wound ID")["Area (cm²)"]
        .transform("first")
    )

    prepared["Elapsed Time (day)"] = (
        prepared["Time (day)"]
        - prepared.groupby("Wound ID")["Time (day)"]
        .transform("first")
    )

    prepared["Normalized Area"] = (
        prepared["Area (cm²)"]
        / prepared["Baseline Area (cm²)"]
    )

    prepared["Log Normalized Area"] = np.log(
        prepared["Normalized Area"]
    )

    return sort_wound_table(prepared)


def create_wound_summary(prepared):

    summary = (
        prepared.groupby("Wound ID", sort=False)
        .agg(
            Number_of_Observations=("Time (day)", "count"),
            First_Recorded_Day=("Time (day)", "min"),
            Last_Recorded_Day=("Time (day)", "max"),
            Baseline_Area_cm2=("Baseline Area (cm²)", "first"),
            Latest_Area_cm2=("Area (cm²)", "last"),
            Latest_Normalized_Area=("Normalized Area", "last")
        )
        .reset_index()
    )

    summary["_sort_key"] = summary["Wound ID"].apply(
        wound_sort_key
    )

    return (
        summary.sort_values("_sort_key")
        .drop(columns=["_sort_key"])
        .reset_index(drop=True)
    )


# ============================================================
# GAUSSIAN PROCESS REGRESSION MODEL CONFIGURATION
# ============================================================

def create_gpr_model():

    kernel = (
        ConstantKernel(
            1.0,
            constant_value_bounds=(1e-3, 1e3)
        )
        * Matern(
            length_scale=1.0,
            length_scale_bounds=(1e-2, 1e2),
            nu=1.5
        )
        + WhiteKernel(
            noise_level=0.01,
            noise_level_bounds=(1e-5, 1e1)
        )
    )

    return GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=N_RESTARTS,
        random_state=RANDOM_STATE
    )


# ============================================================
# GPR MODEL TRAINING AND TIME SCALING
# ============================================================

def train_gpr_model(training_data):

    X_train = training_data[
        ["Elapsed Time (day)"]
    ].values

    y_train = training_data[
        "Log Normalized Area"
    ].values

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    model = create_gpr_model()

    model.fit(
        X_train_scaled,
        y_train
    )

    return model, scaler


def predict_with_gpr(model, scaler, elapsed_days):

    X = np.array(elapsed_days).reshape(-1, 1)

    X_scaled = scaler.transform(X)

    predicted_log, predicted_std = model.predict(
        X_scaled,
        return_std=True
    )

    predicted_area = np.exp(predicted_log)

    lower_area = np.exp(
        predicted_log - CONFIDENCE_LEVEL * predicted_std
    )

    upper_area = np.exp(
        predicted_log + CONFIDENCE_LEVEL * predicted_std
    )

    return (
        predicted_area,
        lower_area,
        upper_area,
        predicted_std
    )


# ============================================================
# TEMPORAL HOLDOUT MODEL EVALUATION
# ============================================================

def evaluate_gpr_model(prepared):

    training_indices = []
    testing_indices = []

    for wound_id, group in prepared.groupby(
        "Wound ID",
        sort=False
    ):

        indices = group.index.tolist()

        if len(indices) >= 2:

            training_indices.extend(indices[:-1])
            testing_indices.append(indices[-1])

    if not testing_indices:

        raise ValueError(
            "Not enough observations for temporal holdout evaluation."
        )

    training_data = prepared.loc[
        training_indices
    ].copy()

    testing_data = prepared.loc[
        testing_indices
    ].copy()

    training_data = sort_wound_table(training_data)
    testing_data = sort_wound_table(testing_data)

    model, scaler = train_gpr_model(training_data)

    (
        predicted_normalized,
        lower_normalized,
        upper_normalized,
        predicted_std
    ) = predict_with_gpr(
        model,
        scaler,
        testing_data["Elapsed Time (day)"].values
    )

    predictions = testing_data[
        [
            "Wound ID",
            "Time (day)",
            "Baseline Area (cm²)",
            "Area (cm²)",
            "Normalized Area"
        ]
    ].copy()

    predictions = predictions.rename(
        columns={
            "Area (cm²)": "Actual Area (cm²)",
            "Normalized Area": "Actual Normalized Area"
        }
    )

    predictions["Predicted Normalized Area"] = predicted_normalized

    predictions["Predicted Area (cm²)"] = (
        predicted_normalized
        * predictions["Baseline Area (cm²)"].values
    )

    predictions["Lower 95% Area (cm²)"] = (
        lower_normalized
        * predictions["Baseline Area (cm²)"].values
    )

    predictions["Upper 95% Area (cm²)"] = (
        upper_normalized
        * predictions["Baseline Area (cm²)"].values
    )

    predictions["Prediction Std (Log)"] = predicted_std

    predictions["Area Error (cm²)"] = (
        predictions["Actual Area (cm²)"]
        - predictions["Predicted Area (cm²)"]
    )

    predictions["Absolute Error (cm²)"] = (
        predictions["Area Error (cm²)"].abs()
    )

    predictions["Normalized Area Error"] = (
        predictions["Actual Normalized Area"]
        - predictions["Predicted Normalized Area"]
    )

    predictions["Within 95% Interval"] = (
        (
            predictions["Actual Area (cm²)"]
            >= predictions["Lower 95% Area (cm²)"]
        )
        &
        (
            predictions["Actual Area (cm²)"]
            <= predictions["Upper 95% Area (cm²)"]
        )
    )

    predictions = sort_wound_table(predictions)

    actual = predictions["Actual Area (cm²)"]
    predicted = predictions["Predicted Area (cm²)"]

    actual_normalized = predictions["Actual Normalized Area"]
    predicted_normalized = predictions["Predicted Normalized Area"]

    metrics = pd.DataFrame([{
        "Number of Held-out Observations": len(predictions),
        "MAE (cm²)": mean_absolute_error(actual, predicted),
        "RMSE (cm²)": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "Normalized MAE": mean_absolute_error(
            actual_normalized,
            predicted_normalized
        ),
        "Normalized RMSE": np.sqrt(
            mean_squared_error(
                actual_normalized,
                predicted_normalized
            )
        ),
        "95% Prediction Interval Coverage (%)": (
            predictions["Within 95% Interval"].mean() * 100
        ),
        "R²": (
            r2_score(actual, predicted)
            if len(predictions) >= 2
            else np.nan
        )
    }])

    return predictions, metrics


# ============================================================
# FUTURE WOUND-AREA FORECASTING
# ============================================================

def generate_future_forecasts(prepared):

    final_model, final_scaler = train_gpr_model(prepared)

    records = []

    for wound_id, group in prepared.groupby(
        "Wound ID",
        sort=False
    ):

        group = group.sort_values("Time (day)")

        baseline_area = group["Baseline Area (cm²)"].iloc[0]
        last_day = group["Time (day)"].iloc[-1]
        last_elapsed = group["Elapsed Time (day)"].iloc[-1]

        future_elapsed = [
            last_elapsed + days
            for days in FORECAST_DAYS
        ]

        (
            predicted,
            lower,
            upper,
            predicted_std
        ) = predict_with_gpr(
            final_model,
            final_scaler,
            future_elapsed
        )

        for index, days in enumerate(FORECAST_DAYS):

            records.append({
                "Wound ID": wound_id,
                "Last Recorded Day": last_day,
                "Forecast Horizon (days)": days,
                "Forecast Day": last_day + days,
                "Baseline Area (cm²)": baseline_area,
                "Predicted Normalized Area": predicted[index],
                "Predicted Area (cm²)": (
                    predicted[index] * baseline_area
                ),
                "Lower 95% Area (cm²)": (
                    lower[index] * baseline_area
                ),
                "Upper 95% Area (cm²)": (
                    upper[index] * baseline_area
                ),
                "Prediction Std (Log)": predicted_std[index]
            })

    forecasts = pd.DataFrame(records)

    forecasts["_sort_key"] = forecasts["Wound ID"].apply(
        wound_sort_key
    )

    forecasts = forecasts.sort_values(
        by=["_sort_key", "Forecast Horizon (days)"]
    )

    forecasts = (
        forecasts.drop(columns=["_sort_key"])
        .reset_index(drop=True)
    )

    return forecasts, final_model


# ============================================================
# FIGURE SAVING
# ============================================================

def save_figure(fig, figure_path, filename):

    destination = figure_path / filename

    fig.savefig(
        destination,
        dpi=300,
        bbox_inches="tight"
    )

    if not destination.exists() or destination.stat().st_size == 0:

        raise RuntimeError(
            f"Could not save figure: {destination}"
        )




# ============================================================
# DATA VISUALIZATION AND GRAPH GENERATION
# ============================================================

def generate_all_figures(
    prepared,
    predictions,
    forecasts,
    figure_path
):

    # FIGURE 1: OBSERVED NORMALIZED PROGRESSION

    fig, ax = plt.subplots(figsize=(12, 7))

    for wound_id, group in prepared.groupby(
        "Wound ID",
        sort=False
    ):

        ax.plot(
            group["Elapsed Time (day)"],
            group["Normalized Area"],
            marker="o",
            label=wound_id
        )

    ax.set_title("Observed Normalized Wound-Area Progression")
    ax.set_xlabel("Elapsed Time (day)")
    ax.set_ylabel("Normalized Wound Area")
    ax.grid(True, alpha=0.3)

    ax.legend(
        title="Wound ID",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    fig.tight_layout()

    save_figure(
        fig,
        figure_path,
        "01_observed_normalized_progression.png"
    )

    # FIGURE 2: ACTUAL VS PREDICTED

    fig, ax = plt.subplots(figsize=(8, 7))

    actual = predictions["Actual Area (cm²)"]
    predicted = predictions["Predicted Area (cm²)"]

    ax.scatter(actual, predicted, s=65)

    minimum = min(actual.min(), predicted.min())
    maximum = max(actual.max(), predicted.max())

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        label="Perfect prediction"
    )

    ax.set_title("Actual vs. Predicted Wound Area")
    ax.set_xlabel("Actual Area (cm²)")
    ax.set_ylabel("Predicted Area (cm²)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    save_figure(
        fig,
        figure_path,
        "02_actual_vs_predicted.png"
    )

    # FIGURE 3: PER-WOUND PREDICTIONS

    fig, ax = plt.subplots(figsize=(10, 7))

    for _, row in predictions.iterrows():

        ax.scatter(
            row["Actual Area (cm²)"],
            row["Predicted Area (cm²)"],
            s=65
        )

        ax.annotate(
            row["Wound ID"],
            (
                row["Actual Area (cm²)"],
                row["Predicted Area (cm²)"]
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8
        )

    minimum = min(
        predictions["Actual Area (cm²)"].min(),
        predictions["Predicted Area (cm²)"].min()
    )

    maximum = max(
        predictions["Actual Area (cm²)"].max(),
        predictions["Predicted Area (cm²)"].max()
    )

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        label="Perfect prediction"
    )

    ax.set_title("Per-Wound Temporal Holdout Predictions")
    ax.set_xlabel("Actual Area (cm²)")
    ax.set_ylabel("Predicted Area (cm²)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    save_figure(
        fig,
        figure_path,
        "03_per_wound_predictions.png"
    )

    # FIGURE 4: RESIDUALS

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.scatter(
        predictions["Predicted Area (cm²)"],
        predictions["Area Error (cm²)"],
        s=65
    )

    ax.axhline(0, linestyle="--")

    ax.set_title("GPR Residual Plot")
    ax.set_xlabel("Predicted Area (cm²)")
    ax.set_ylabel("Residual / Prediction Error (cm²)")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    save_figure(
        fig,
        figure_path,
        "04_gpr_residuals.png"
    )

    # FIGURE 5: PREDICTION INTERVALS

    fig, ax = plt.subplots(figsize=(12, 7))

    positions = np.arange(len(predictions))

    predicted_values = predictions[
        "Predicted Area (cm²)"
    ].values

    lower_errors = (
        predicted_values
        - predictions["Lower 95% Area (cm²)"].values
    )

    upper_errors = (
        predictions["Upper 95% Area (cm²)"].values
        - predicted_values
    )

    ax.errorbar(
        positions,
        predicted_values,
        yerr=[lower_errors, upper_errors],
        fmt="o",
        capsize=4,
        label="Predicted area and 95% interval"
    )

    ax.scatter(
        positions,
        predictions["Actual Area (cm²)"],
        marker="x",
        s=65,
        label="Actual area"
    )

    ax.set_xticks(positions)

    ax.set_xticklabels(
        predictions["Wound ID"],
        rotation=45
    )

    ax.set_title("GPR Prediction Intervals")
    ax.set_xlabel("Wound ID")
    ax.set_ylabel("Wound Area (cm²)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    save_figure(
        fig,
        figure_path,
        "05_prediction_intervals.png"
    )

    # FIGURE 6: FUTURE FORECASTS

    fig, ax = plt.subplots(figsize=(13, 8))

    for wound_id, group in prepared.groupby(
        "Wound ID",
        sort=False
    ):

        group = group.sort_values("Time (day)")

        ax.plot(
            group["Time (day)"],
            group["Normalized Area"],
            marker="o",
            linewidth=1.2,
            label=f"{wound_id} observed"
        )

        future = forecasts[
            forecasts["Wound ID"] == wound_id
        ].sort_values("Forecast Day")

        if not future.empty:

            ax.plot(
                future["Forecast Day"],
                future["Predicted Normalized Area"],
                marker="x",
                linestyle="--",
                label=f"{wound_id} forecast"
            )

            ax.fill_between(
                future["Forecast Day"],
                (
                    future["Lower 95% Area (cm²)"]
                    / future["Baseline Area (cm²)"]
                ),
                (
                    future["Upper 95% Area (cm²)"]
                    / future["Baseline Area (cm²)"]
                ),
                alpha=0.10
            )

    ax.set_title("Exploratory Future Wound-Area Forecasts")
    ax.set_xlabel("Recorded and Forecast Day")
    ax.set_ylabel("Normalized Wound Area")
    ax.grid(True, alpha=0.3)

    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=7
    )

    fig.tight_layout()

    save_figure(
        fig,
        figure_path,
        "06_exploratory_forecasts.png"
    )

    # IMPORTANT:
    # Do not close figures here.
    # They will be displayed together by plt.show().


# ============================================================
# CSV OUTPUT FILE GENERATION
# ============================================================

def save_output_files(
    output_path,
    original_data,
    prepared,
    summary,
    predictions,
    metrics,
    forecasts
):

    output_tables = {
        "validated_dataset.csv": original_data,
        "prepared_normalized_dataset.csv": prepared,
        "wound_summary.csv": summary,
        "temporal_holdout_predictions.csv": predictions,
        "gpr_performance_metrics.csv": metrics,
        "future_forecasts.csv": forecasts
    }

    for filename, dataframe in output_tables.items():

        destination = output_path / filename

        dataframe.to_csv(
            destination,
            index=False,
            encoding="utf-8-sig"
        )




# ============================================================
# MAIN ANALYSIS AND RESULTS GENERATION
# ============================================================

def main():

    print_section("WOUND-AREA PROGRESSION — GPR ANALYSIS")

    # DATASET LOCATION

    csv_path = locate_dataset()

    output_path, figure_path = create_output_folders()

    print("Dataset:", csv_path)
    print("Output folder:", output_path)
    print("Figure folder:", figure_path)

    # DATASET LOADING AND VALIDATION

    print_section("DATASET LOADING AND VALIDATION")

    original_data = load_and_validate_dataset(csv_path)

    print("Total observations:", len(original_data))
    print("Total wounds:", original_data["Wound ID"].nunique())

    display_table(
        "VALIDATED DATASET",
        original_data
    )

    # DATA PREPARATION

    print_section("WOUND-AREA NORMALIZATION AND TIME PREPARATION")

    prepared = prepare_wound_data(original_data)

    display_table(
        "PREPARED NORMALIZED DATASET",
        prepared
    )

    summary = create_wound_summary(prepared)

    display_table(
        "WOUND DATASET SUMMARY",
        summary
    )

    # GPR TEMPORAL HOLDOUT EVALUATION

    print_section("GPR TEMPORAL HOLDOUT MODEL EVALUATION")

    predictions, metrics = evaluate_gpr_model(prepared)

    display_table(
        "TEMPORAL HOLDOUT PREDICTIONS",
        predictions
    )

    display_table(
        "GPR MODEL PERFORMANCE METRICS",
        metrics
    )

    # FUTURE FORECASTING

    print_section("EXPLORATORY FUTURE WOUND-AREA FORECASTING")

    forecasts, final_model = generate_future_forecasts(prepared)

    display_table(
        "FUTURE WOUND-AREA FORECASTS",
        forecasts
    )

    print("\nOptimized GPR kernel:")
    print(final_model.kernel_)

    # SAVE CSV FILES

    print_section("SAVING CSV OUTPUT FILES")

    save_output_files(
        output_path,
        original_data,
        prepared,
        summary,
        predictions,
        metrics,
        forecasts
    )

    # GENERATE AND SAVE FIGURES

    print_section("GENERATING AND SAVING FIGURES")

    generate_all_figures(
        prepared,
        predictions,
        forecasts,
        figure_path
    )

    # DISPLAY ALL FIGURES ON SCREEN.
    # Close the graph windows to finish the program.

    print("\nOpening all generated figures...")
    plt.show()


# ============================================================
# PROGRAM EXECUTION
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\n")
        print("=" * 105)
        print("PROGRAM EXECUTION ERROR")
        print("=" * 105)

        print(type(error).__name__ + ":")
        print(error)

        raise
