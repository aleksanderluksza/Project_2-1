if "%~1"=="" (
    echo Usage: run-all.bat [VENV_PATH] [BATCH_SCRIPT]
    pause
    exit /b 1
)
if "%~2"=="" (
    echo Usage: run-all.bat [VENV_PATH] [BATCH_SCRIPT]
    pause
    exit /b 1
)

set "VENV_PATH=%~1"
set "BATCH_SCRIPT=%~2"

@echo off
echo Activating Python virtual environment...
call "%VENV_PATH%\Scripts\activate.bat"

if errorlevel 1 (
    echo Failed to activate virtual environment!
    pause
    exit /b 1
)
python "%BATCH_SCRIPT%" --base-config ml-agents/config/ppo/3DBall.yaml --env ml-agents/builds/3dball/UnityEnvironment.exe --game 3DBall --steps 100000 250000 500000 --repeats 2

python "%BATCH_SCRIPT%" --base-config ml-agents/config/ppo/FoodCollector.yaml --env ml-agents/builds/foodcollector/UnityEnvironment.exe --game FoodCollector --steps 100000 250000 500000 --repeats 2

python "%BATCH_SCRIPT%" --base-config ml-agents/config/ppo/Pyramids.yaml --env ml-agents/builds/pyramids/UnityEnvironment.exe --game pyramid --steps 100000 250000 500000 --repeats 2

python "%BATCH_SCRIPT%" --base-config ml-agents/config/ppo/Sorter_curriculum.yaml --env ml-agents/builds/sorter/UnityEnvironment.exe --game Sorter --steps 100000 250000 500000 --repeats 2

echo All experiments completed!
pause

