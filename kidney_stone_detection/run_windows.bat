@echo off
echo Creating virtual environment...
python -m venv .venv
call .venv\Scripts\activate
pip install -r requirements.txt
echo.
echo Put the dataset into dataset\Normal and dataset\stone
echo Then run: python backend\train.py
echo Then run: uvicorn backend.main:app --reload
pause
