@echo off
setlocal enableextensions
rem ============================================================
rem  WhisperX Studio launcher
rem  Double-click, or run from a shell. Picks a server to start.
rem
rem  IMPORTANT: the backend is started with its own venv python
rem  (.venv\Scripts\python.exe) and NEVER through `uv run`/`uv sync`,
rem  which would replace CUDA torch with CPU-only torch.
rem ============================================================

rem --- repo root = directory this script lives in ---
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "PY=%ROOT%\backend\.venv\Scripts\python.exe"
set "BACKEND_DIR=%ROOT%\backend"
set "FRONTEND_DIR=%ROOT%\frontend"
set "BACKEND_URL=http://localhost:8000"
set "FRONTEND_URL=http://localhost:5173"

rem --- self-reentry: `easy_run.bat backend|frontend` runs that server in THIS window ---
if /i "%~1"=="backend"  goto run_backend
if /i "%~1"=="frontend" goto run_frontend

:menu
cls
echo.
echo   WhisperX Studio launcher
echo   ------------------------
echo.
echo   [1] Backend    ^(FastAPI on :8000^)
echo   [2] Frontend   ^(Vite   on :5173^)
echo   [3] Both       ^(two windows^)
echo   [4] Check env  ^(venv + torch CUDA + npm deps^)
echo   [5] Quit
echo.
choice /c 12345 /n /m "   Pick: "
if errorlevel 5 goto :eof
if errorlevel 4 goto check_env
if errorlevel 3 goto both
if errorlevel 2 goto only_frontend
if errorlevel 1 goto only_backend
goto menu

:only_backend
call :preflight_backend
if errorlevel 1 goto hold
start "WhisperX Backend"  cmd /k call "%~f0" backend
echo   Backend starting in a new window -^> %BACKEND_URL%/health
goto hold

:only_frontend
call :preflight_frontend
if errorlevel 1 goto hold
start "WhisperX Frontend" cmd /k call "%~f0" frontend
echo   Frontend starting in a new window -^> %FRONTEND_URL%
goto hold

:both
call :preflight_backend
call :preflight_frontend
start "WhisperX Backend"  cmd /k call "%~f0" backend
start "WhisperX Frontend" cmd /k call "%~f0" frontend
echo   Both starting. Frontend: %FRONTEND_URL%   Backend: %BACKEND_URL%
echo   ^(First load takes a moment while Vite and uvicorn come up.^)
goto hold

:run_backend
cd /d "%BACKEND_DIR%"
echo   Starting backend with venv python ^(not uv^)...
"%PY%" -m uvicorn whisperx_project.api:app --port 8000
echo.
echo   Backend stopped. Close this window when done.
pause
goto :eof

:run_frontend
cd /d "%FRONTEND_DIR%"
call npm run dev
echo.
echo   Frontend stopped. Close this window when done.
pause
goto :eof

rem ---------- preflight checks ----------

:preflight_backend
if not exist "%PY%" (
    echo   [!] Backend venv python not found: %PY%
    echo       Create it with:  cd backend ^&^& uv venv .venv  ^(then install CUDA torch + deps^)
    exit /b 1
)
if not exist "%BACKEND_DIR%\src\whisperx_project\api.py" (
    echo   [!] %BACKEND_DIR%\src\whisperx_project\api.py not found.
    exit /b 1
)
exit /b 0

:preflight_frontend
if not exist "%FRONTEND_DIR%\package.json" (
    echo   [!] %FRONTEND_DIR%\package.json not found.
    exit /b 1
)
if not exist "%FRONTEND_DIR%\node_modules" (
    echo   [i] frontend\node_modules missing - running "npm install"...
    pushd "%FRONTEND_DIR%"
    call npm install
    set "RC=%errorlevel%"
    popd
    if not "%RC%"=="0" echo   [!] npm install reported errors.
)
exit /b 0

:check_env
echo.
echo   == backend venv python ==
if exist "%PY%" (echo     OK     %PY%) else (echo     MISSING %PY%)
echo.
echo   == torch CUDA check ^(a few seconds^) ==
if exist "%PY%" (
    "%PY%" -c "import torch; print('    cuda', torch.cuda.is_available(), '| torch', torch.__version__)"
) else (
    echo     skip ^(no venv python^)
)
echo.
echo   == frontend deps ==
if exist "%FRONTEND_DIR%\node_modules" (echo     OK     node_modules) else (echo     MISSING node_modules - run:  npm install  in frontend^)
echo.

:hold
echo.
pause
goto menu
