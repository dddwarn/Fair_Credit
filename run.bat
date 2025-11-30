@echo off
REM === Activate virtual environment ===
call venv\Scripts\activate

REM === Run the main project script ===
python src\run_pipeline.py

REM === Notify completion ===
echo ------------------------------------------
echo Project Finished! Results saved in outputs/.
echo ------------------------------------------
pause
