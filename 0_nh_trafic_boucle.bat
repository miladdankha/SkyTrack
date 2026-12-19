@echo off
rem 0_nh_trafic_boucle.bat : lance le trafic (7 voitures). AirSimNH doit etre charge.
rem Les graphismes ne sont PAS reduits : memes conditions que les series de mesure du 09/12/2026.
rem (pour reduire ombres/vegetation sur un PC lent : python reglages_graphiques.py leger, a declarer en demo)
cd /d C:\SkyTrack
call C:\Colosseum\skytrack-env\Scripts\activate.bat
python -u trafic_boucle.py
