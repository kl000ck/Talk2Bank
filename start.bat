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
    echo [1/5] Создаю виртуальное окружение .venv...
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
    echo [1/5] Виртуальное окружение найдено.
)

"%PYTHON%" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if errorlevel 1 (
    echo Нужен Python 3.10 или новее.
    goto :error
)

"%PYTHON%" -c "import fastapi, uvicorn, openai, pydantic_settings, httpx" >nul 2>nul
if errorlevel 1 (
    echo [2/5] Устанавливаю зависимости...
    "%PYTHON%" -m pip install --upgrade pip
    "%PYTHON%" -m pip install "fastapi>=0.110" "uvicorn[standard]>=0.29" "openai>=1.40" "pydantic>=2.6" "pydantic-settings>=2.2" "httpx>=0.27"
    if errorlevel 1 (
        echo Не удалось установить зависимости. Проверьте интернет и запустите снова.
        goto :error
    )
) else (
    echo [2/5] Зависимости уже установлены.
)

if not exist "%APP_DIR%\.env" (
    if exist "%APP_DIR%\.env.example" (
        copy /Y "%APP_DIR%\.env.example" "%APP_DIR%\.env" >nul
        echo [3/5] Создан bank-agent\.env из .env.example
        echo       Проверьте настройки моделей и SMS.
    )
) else (
    echo [3/5] Файл bank-agent\.env найден.
)

rem ===== Локальная модель: Ollama должна быть запущена ДО сервера =====
set "OLLAMA_URL=http://127.0.0.1:11434"
set "OLLAMA_MODEL=qwen2.5:7b-instruct"
for /f "usebackq tokens=1,* delims==" %%A in (`findstr /b /c:"LOCAL_MODEL=" "%APP_DIR%\.env" 2^>nul`) do set "OLLAMA_MODEL=%%B"

echo [4/5] Проверяю Ollama и модель %OLLAMA_MODEL%...
set "OLLAMA_EXE="
where ollama >nul 2>nul
if not errorlevel 1 set "OLLAMA_EXE=ollama"
if not defined OLLAMA_EXE if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" set "OLLAMA_EXE=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if not defined OLLAMA_EXE if exist "%ProgramFiles%\Ollama\ollama.exe" set "OLLAMA_EXE=%ProgramFiles%\Ollama\ollama.exe"

call :ollama_api
if not errorlevel 1 (
    call :ollama_ready
    if not errorlevel 1 (
        echo       Ollama уже запущена, модель готова.
    ) else (
        echo       Ollama запущена, но модели %OLLAMA_MODEL% нет.
        if defined OLLAMA_EXE (
            echo       Выполните один раз: "%OLLAMA_EXE%" pull %OLLAMA_MODEL%
        ) else (
            echo       Выполните один раз: ollama pull %OLLAMA_MODEL%
        )
    )
    goto :ollama_done
)

if not defined OLLAMA_EXE (
    echo       Ollama не найдена.
    echo       Установите её с https://ollama.com/download и выполните:
    echo         ollama pull %OLLAMA_MODEL%
    echo       Сервер запустится, но локальная модель будет недоступна.
    goto :ollama_done
)

echo       Запускаю Ollama...
start "" /min "%OLLAMA_EXE%" serve
call :wait_ollama
if errorlevel 1 (
    echo       Ollama не ответила за 30 секунд.
    echo       Проверьте вручную: ollama serve
    goto :ollama_done
)

call :ollama_ready
if errorlevel 1 (
    echo       Модель %OLLAMA_MODEL% не найдена.
    echo       Выполните один раз: "%OLLAMA_EXE%" pull %OLLAMA_MODEL%
) else (
    echo       Ollama и модель готовы.
)
:ollama_done

if not defined NO_BROWSER (
    echo [5/5] Открываю %URL% ...
    start "" /b powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 3; Start-Process '%URL%'"
) else (
    echo [5/5] Автооткрытие браузера отключено.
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

:ollama_api
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Invoke-RestMethod -Uri '%OLLAMA_URL%/api/tags' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }" >nul 2>nul
exit /b %ERRORLEVEL%

:ollama_ready
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $r = Invoke-RestMethod -Uri '%OLLAMA_URL%/api/tags' -TimeoutSec 3; if ($r.models.name -contains '%OLLAMA_MODEL%') { exit 0 } } catch {}; exit 1" >nul 2>nul
exit /b %ERRORLEVEL%

:wait_ollama
set /a OLLAMA_TRIES=0
:wait_ollama_loop
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Invoke-RestMethod -Uri '%OLLAMA_URL%/api/tags' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }" >nul 2>nul
if not errorlevel 1 exit /b 0
set /a OLLAMA_TRIES+=1
if %OLLAMA_TRIES% GEQ 30 exit /b 1
timeout /t 1 /nobreak >nul
goto :wait_ollama_loop

:error
echo.
echo Запуск отменён.
pause
exit /b 1
