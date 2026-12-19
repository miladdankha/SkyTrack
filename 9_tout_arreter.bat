@echo off
rem 9_tout_arreter.bat : ferme TOUS les programmes Python et les fenetres de commandes (series, trafic, pilote bloques).
rem AirSimNH reste ouvert.
taskkill /F /IM python.exe > nul 2>&1
taskkill /F /IM cmd.exe > nul 2>&1
