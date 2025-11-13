@echo off
echo ============================================
echo   AI Trading Predictor - Starting Servers
echo ============================================
echo.

REM Start Backend (FastAPI)
echo [1/2] Starting FastAPI Backend...
start cmd /k "cd backend && ..\venv\Scripts\activate && python main.py"
timeout /t 3 /nobreak > nul

REM Start Frontend (React)
echo [2/2] Starting React Frontend...
start cmd /k "npm run dev"
timeout /t 2 /nobreak > nul

echo.
echo ============================================
echo   Servers Starting...
echo ============================================
echo   Backend:  http://localhost:8000
echo   Frontend: http://localhost:5173
echo ============================================
echo.
echo Press any key to close this window...
pause > nul
