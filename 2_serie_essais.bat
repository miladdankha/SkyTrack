@echo off
rem 2_serie_essais.bat : UNE serie de 6 essais automatiques de 120 s dans la configuration de demonstration
rem (pilote_interactif.py v14, 12 m, sans montee). AirSimNH doit etre lance et charge (0_nh_ville.bat), rien d'autre.
rem Usage : 2_serie_essais.bat NOM_DE_SERIE      (par defaut : serie_test). Resultats : logs\NOM\ et logs\bilan_NOM.txt
rem Duree : environ 25 min. Pour arreter proprement entre deux essais : creer un fichier arret_serie.txt dans C:\SkyTrack.
cd /d C:\SkyTrack
call C:\Colosseum\skytrack-env\Scripts\activate.bat
set SERIE=%1
if "%SERIE%"=="" set SERIE=serie_test
if not exist logs mkdir logs
mkdir logs\%SERIE% 2> nul
python -c "import time;open('logs/debut_serie.txt','w').write(str(time.time()))"
start "trafic" /min cmd /c "call C:\Colosseum\skytrack-env\Scripts\activate.bat && python -u trafic_boucle.py > logs\trafic_serie.log 2>&1"
timeout /t 12 /nobreak > nul
for %%V in (cible_sky_track trafic_5 trafic_6 trafic_7 trafic_1 trafic_4) do (
  echo === %SERIE% : essai %%V ===
  if not exist arret_serie.txt python -u pilote_interactif.py --rapide --profondeur-alternee --sans-securite --hauteur 12 --distance 20 --vitesse-max 16 --vitesse-plausible 22 --accel-max 8 --imgsz 960 --modele yolo26s.pt --depart-drone -6.75 -100 --cap-depart 0 --essai %%V --duree-essai 120 --essai-retour --sans-evitement > logs\%SERIE%\essai_%%V.log 2>&1
)
echo stop > stop_trafic.txt
timeout /t 6 /nobreak > nul
python -u bilan_essais.py > logs\bilan_%SERIE%.txt 2>&1
copy /y trafic_verite.csv logs\%SERIE%\trafic_verite.csv > nul
python -u evaluation_series.py %SERIE%
type logs\bilan_%SERIE%.txt
pause
