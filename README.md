# Wound Area Progression Prediction Using Gaussian Process Regression

## Project Overview

This project implements Gaussian Process Regression (GPR) to model and forecast wound-area progression using time-based measurements extracted from published wound case reports and case series.

The model uses elapsed time as its input feature and log-transformed normalized wound area as its target variable. A Matérn 3/2 kernel is used to estimate wound-area progression and generate future predictions.

## Dataset

The study dataset contains 48 observations from 15 published wound cases collected from multiple countries.

The dataset includes the following variables:

- Wound ID
- Time (day)
- Length (cm)
- Width (cm)
- Area (cm²)

Dataset availability is subject to the licensing, attribution, and privacy requirements of the original sources. See the dataset documentation before redistribution.

## Methodology

The implemented workflow includes:

1. Data validation and preprocessing
2. Baseline wound-area calculation
3. Elapsed-time calculation
4. Wound-area normalization
5. Log transformation
6. Gaussian Process Regression using a Matérn 3/2 kernel
7. Temporal holdout validation
8. Model performance evaluation
9. Future forecasting at 7, 14, and 30 days

## Requirements

Python 3.11 or a compatible Python version, with the libraries listed in `requirements.txt`.

## How to Run

1. Download or clone this repository.
2. Install the required libraries:

   `pip install -r requirements.txt`

3. Make sure the permitted dataset CSV is in the same directory as the Python script and has the expected filename.
4. Run the program:

   `python "Wound - GPR.py"`

## Outputs

The program generates processed datasets, wound summaries, temporal holdout predictions, performance metrics, future forecasts, and visualization files.

## Limitations

The model is exploratory and is based on a small, heterogeneous collection of published wound cases. It uses elapsed time as its only predictor and is not intended to replace clinical assessment or decision-making.
