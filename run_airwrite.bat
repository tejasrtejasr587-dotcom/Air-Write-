@echo off
cd /d "%~dp0"
if exist ".venv-airwrite\Scripts\python.exe" (
    ".venv-airwrite\Scripts\python.exe" -m airwrite %*
) else if exist "%USERPROFILE%\AppData\Local\Programs\Python\Python311\python.exe" (
    "%USERPROFILE%\AppData\Local\Programs\Python\Python311\python.exe" -m airwrite %*
) else (
    py -3.11 -m airwrite %*
)
