@echo off
TITLE Train Drowsiness Detection Models
COLOR 0B

echo ===================================================
echo   Model Training Launcher
echo ===================================================
echo.
echo Select the model you want to train:
echo [1] Train CNN (Spatial Feature Classifier)
echo [2] Train LSTM (Temporal Sequence Classifier)
echo.

set /p choice="Enter your choice (1 or 2): "

call venv\Scripts\activate.bat

IF "%choice%"=="1" (
    echo.
    echo Make sure you have your dataset ready in a folder!
    set /p dataset="Enter the path to your dataset directory (e.g., ./dataset): "
    python training\train_cnn.py --data_dir "%dataset%"
) ELSE IF "%choice%"=="2" (
    echo.
    echo Running LSTM training with synthetic data generation...
    python training\train_lstm.py --synthetic --epochs 50
) ELSE (
    echo Invalid choice. Exiting...
)

echo.
pause
