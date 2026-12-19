@echo off
cd /d C:\SkyTrack
call C:\Colosseum\skytrack-env\Scripts\activate.bat
python -u pilote_interactif.py --rapide --profondeur-alternee --sans-securite --hauteur 12 --distance 20 --vitesse-max 16 --vitesse-plausible 22 --accel-max 8 --imgsz 960 --modele yolo26s.pt --depart-drone -6.75 -100 --cap-depart 0 --sans-evitement > logs\pilote_nh.log 2>&1
