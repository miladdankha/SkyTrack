@echo off
rem 3_mesure_directe.bat : UN essai automatique de 120 s (config de demo, 12 m) puis la mesure, pour le jury (~4 min).
rem AirSimNH doit etre charge ; ce script lance lui-meme le trafic (lancer 9_tout_arreter.bat avant).
rem Usage : 3_mesure_directe.bat [voiture]   (cible_sky_track par defaut ; trafic_1, trafic_4, trafic_5, trafic_6, trafic_7)
cd /d C:\SkyTrack
call C:\Colosseum\skytrack-env\Scripts\activate.bat
set VOITURE=%1
if "%VOITURE%"=="" set VOITURE=cible_sky_track
set SERIE=jury_%VOITURE%
mkdir logs\%SERIE% 2> nul
python -c "import time;open('logs/debut_serie.txt','w').write(str(time.time()))"
start "trafic" /min cmd /c "call C:\Colosseum\skytrack-env\Scripts\activate.bat && python -u trafic_boucle.py > logs\trafic_serie.log 2>&1"
timeout /t 12 /nobreak > nul
python -u pilote_interactif.py --rapide --profondeur-alternee --sans-securite --hauteur 12 --distance 20 --vitesse-max 16 --vitesse-plausible 22 --accel-max 8 --imgsz 960 --modele yolo26s.pt --depart-drone -6.75 -100 --cap-depart 0 --essai %VOITURE% --duree-essai 120 --essai-retour --sans-evitement > logs\%SERIE%\essai_%VOITURE%.log 2>&1
echo stop > stop_trafic.txt
timeout /t 6 /nobreak > nul
copy /y trafic_verite.csv logs\%SERIE%\trafic_verite.csv > nul
python -u bilan_essais.py > logs\bilan_%SERIE%.txt 2>&1
type logs\bilan_%SERIE%.txt
python -u evaluation_series.py %SERIE%
pause
