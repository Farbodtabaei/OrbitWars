@echo off
REM Windows batch script to launch GPU training in WSL
REM Usage: train_gpu.bat [generations] [population]

set GENERATIONS=%1
set POPULATION=%2

if "%GENERATIONS%"=="" set GENERATIONS=50
if "%POPULATION%"=="" set POPULATION=50

echo ===================================
echo Starting GPU Training in WSL
echo ===================================
echo Generations: %GENERATIONS%
echo Population: %POPULATION%
echo.

wsl -d Ubuntu -- bash /mnt/f/OrbitWars/train_gpu.sh %GENERATIONS% %POPULATION%
