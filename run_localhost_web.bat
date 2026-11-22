@echo off
setlocal
echo Starting Airwrite at localhost. Keep this window open while using the page.
call "%~dp0run_airwrite.bat" --web --open-browser %*
set "AIRWRITE_EXIT_CODE=%ERRORLEVEL%"
if not "%AIRWRITE_EXIT_CODE%"=="0" (
    echo.
    echo Airwrite could not start. The error is shown above.
    pause
)
exit /b %AIRWRITE_EXIT_CODE%
