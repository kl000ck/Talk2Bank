@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "VENV=%ROOT%\.venv"
set "PYTHON=%VENV%\Scripts\python.exe"
set "APP_DIR=%ROOT%\bank-agent"

if not defined PORT set "PORT=8000"
set "URL=http://127.0.0.1:%PORT%"
if /I "%~1"=="dev" set "RELOAD=--reload"
if /I "%~1"=="nobrowser" set "NO_BROWSER=1"

echo.
echo ==========================================
echo   Talk2Bank - запуск приложения
echo ==========================================
echo.

if not exist "%PYTHON%" (
    echo [1/4] Создаю виртуальное окружение .venv...
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 -m venv "%VENV%"
    ) else (
        where python >nul 2>nul
        if errorlevel 1 (
            echo Python не найден. Установите Python 3.10+ с python.org
            goto :error
        )
        python -m venv "%VENV%"
    )
    if errorlevel 1 (
        echo Не удалось создать виртуальное окружение.
        goto :error
    )
) else (
    echo [1/4] Виртуальное окружение найдено.
)

"%PYTHON%" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if errorlevel 1 (
    echo Нужен Python 3.10 или новее.
    goto :error
)

"%PYTHON%" -c "import fastapi, uvicorn, openai, pydantic_settings, httpx" >nul 2>nul
if errorlevel 1 (
    echo [2/4] Устанавливаю зависимости...
    "%PYTHON%" -m pip install --upgrade pip
    "%PYTHON%" -m pip install "fastapi>=0.110" "uvicorn[standard]>=0.29" "openai>=1.40" "pydantic>=2.6" "pydantic-settings>=2.2" "httpx>=0.27"
    if errorlevel 1 (
        echo Не удалось установить зависимости. Проверьте интернет и запустите снова.
        goto :error
    )
) else (
    echo [2/4] Зависимости уже установлены.
)

if not exist "%APP_DIR%\.env" (
    if exist "%APP_DIR%\.env.example" (
        copy /Y "%APP_DIR%\.env.example" "%APP_DIR%\.env" >nul
        echo [3/4] Создан bank-agent\.env из .env.example
        echo       Проверьте EXTERNAL_API_KEY и настройки SMS.
    )
) else (
    echo [3/4] Файл bank-agent\.env найден.
)

if not defined NO_BROWSER (
    echo [4/4] Открываю %URL% ...
    start "" /b powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 3; Start-Process '%URL%'"
) else (
    echo [4/4] Автооткрытие браузера отключено.
)

echo.
echo Сервер: %URL%
echo Остановка: Ctrl+C
echo.

cd /d "%APP_DIR%"
"%PYTHON%" -m uvicorn backend.main:app --host 127.0.0.1 --port %PORT% %RELOAD%
set "EXIT_CODE=%ERRORLEVEL%"
echo.
echo Сервер остановлен, код %EXIT_CODE%.
pause
exit /b %EXIT_CODE%

:error
echo.
echo Запуск отменён.
pause
exit /b 1
