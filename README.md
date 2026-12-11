Time-Series Forecasting with a Temporal Convolutional Network (TCN)

This repository contains the data preprocessing pipeline, model architecture, training routine, and local evaluation for the assignment, focusing on univariate time-series forecasting using a Temporal Convolutional Network (TCN). Note that this is only the code for the TCN implementation which i made, the code of my co-authors is not included in this.

## Scope of Implementation

This part of the codebase covers:
* Loading and normalizing the raw `.mat` time-series dataset (`Xtrain.mat` and test data).
* Transforming the series into supervised learning sequences using a sliding window approach.
* Designing and training a dilated causal 1D Convolutional Neural Network (TCN) in TensorFlow/Keras.
* Tracking training/validation loss curves and evaluating predictive accuracy on a held-out local test split.

---

## Prerequisites & Installation

Ensure you have Python 3.8+ installed along with the required scientific computing and deep learning libraries:

```bash
pip install numpy scipy matplotlib scikit-learn tensorflow
