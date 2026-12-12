Afreen Babar  
December 12, 2026

# ESC 113 Project 2 | Concrete strength prediction

Compare linear regression, a regression tree and 150 bagged trees for predicting concrete compressive strength from seven ingredient quantities and curing age.

## Data

Yeh, I. (1998). [Concrete Compressive Strength](https://doi.org/10.24432/C5PK67). UCI Machine Learning Repository. Original Concrete_Data.xls included unchanged. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Run

Tested in MATLAB Online R2026b with Statistics and Machine Learning Toolbox. Place the extracted files in a writable folder, make it the current MATLAB folder and run

    strength_analysis

The script clears workspace variables and closes figures at startup. Save unrelated work first. The script validates 1,030 rows, prints descriptive statistics and uses rng(113) for the shared 824/206 training and test split. No scaling is applied. It exports seven PNGs in figures, metrics.csv and test_results.csv. The generated verified_results.zip is a convenience copy of the results. Use the individual files included here for review.

## Results

Bagged trees achieved 3.93 MPa MAE, 5.32 MPa RMSE and R² of 0.898. Age and cement ranked highest in split importance. Twelve test predictions missed by more than 10 MPa. See report.pdf for the comparison, limitations and discussion of each plot. Residual means measured minus predicted strength.
