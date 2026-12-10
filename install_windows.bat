@echo off
setlocal

rem Установка LazyNet Inference App для новых пользователей.
rem Обёртка над install.py: ищет интерпретатор (py-лаунчер или python).

set "SCRIPT_DIR=%~dp0"

set "PY_CMD=python"
where py >nul 2>nul
if not errorlevel 1 set "PY_CMD=py -3"

%PY_CMD% "%SCRIPT_DIR%install.py" %*

echo.
echo Код выхода: %errorlevel%
pause

endlocal