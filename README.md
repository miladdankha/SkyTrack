# Sky Track — poursuite visuelle d'une voiture par un drone simulé (AirSim / AirSimNH)

Projet PPE #PPE27-P-3471 — équipe : Mohamed BENNIS NECHBA, Milad DANKHA, Toli INCE, Paul S. de Sacy, Adrien PICARD.
État décrit : **version de démonstration du 09/12/2026** (`pilote_interactif.py` v14, vol à 12 m, sans montée).

## Ce que fait le projet (et ce qu'il ne fait pas)

Un drone quadricoptère **simulé** (AirSim / Colosseum, environnement AirSimNH) décolle d'un trottoir, suit la voiture
sur laquelle l'opérateur clique, puis revient se poser à son point de départ. Un trafic de 7 voitures roule en boucle.

| Mesuré en simulation, 12 essais de 120 s, 09/12/2026 | Résultat |
|---|---|
| Temps sur la bonne voiture (estimation à < 5 m) | 92 % (IC 95 % : 78–100 %) |
| Vraie voiture dans le champ de la caméra | 94 % |
| Distance horizontale de suivi | 23,4 m (consigne 20 m) |
| Temps sur une mauvaise voiture | 0 s sur 1 440 s |
| Collisions | 1 sur 12 essais |
| Retour au départ | 84/84 posés à ≤ 0,1 m (tous les essais) |

**Ne fait pas / limites :** simulation uniquement (pose du drone lue dans le simulateur) ; perd parfois la voiture quand
elle est cachée en freinant, au stop ou en tournant (le drone s'arrête : il faut recliquer) ; ne monte pas au-dessus
des branches (monter fait perdre la cible : 44 % mesuré) ; SUV et voiture de police mal détectés ; carte voxel, A* et
évitement VFH+3D existent (octobre, CityEnviron) mais ne sont pas dans ce dépôt de démonstration.

## Prérequis

| Élément | Version utilisée | Remarque |
|---|---|---|
| Windows | testé sur Windows 10.0.26300.9974 (pilote NVIDIA 621.47) | chemins Windows codés dans les `.bat` |
| GPU NVIDIA + pilote CUDA | RTX 2050 | YOLO26s tourne sur le GPU (≈ 46 ms/image) |
| AirSimNH (binaire Unreal) | dossier `C:\Environnements\AirSimNH\WindowsNoEditor\` | `AirSimNH.zip` de la release Microsoft AirSim v1.8.1-windows : https://github.com/microsoft/AirSim/releases/download/v1.8.1-windows/AirSimNH.zip |
| Colosseum (fork d'AirSim) | branche `ue4.27`, commit `9b00dbf6`, client Python `airsim` 1.8.1 | seul `PythonClient` est nécessaire pour la démo |
| Python | 3.10.11 (venv `C:\Colosseum\skytrack-env`) | 3.11+ non testé (msgpack-rpc ancien) |
| Paquets | voir `requirements.txt` | torch 2.14.1+cu126, ultralytics 8.4.175, opencv 5.0 |
| Poids YOLO | `yolo26s.pt` (fourni, 20 Mo) | modèle COCO d'Ultralytics, non réentraîné |

## Installation

1. Copier ce dépôt dans **`C:\SkyTrack`** (les `.bat` utilisent ce chemin).
2. Installer AirSimNH dans `C:\Environnements\AirSimNH\WindowsNoEditor\` (sinon corriger le chemin dans `0_nh_ville.bat`).
3. Copier `config\settings.json` dans `%USERPROFILE%\Documents\AirSim\settings.json` (caméra « suivi » inclinée de 25°, LiDAR).
4. Créer l'environnement Python :
   ```
   py -3.10 -m venv C:\Colosseum\skytrack-env
   C:\Colosseum\skytrack-env\Scripts\activate
   pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
   pip install -r C:\SkyTrack\requirements.txt
   git clone -b ue4.27 https://github.com/CodexLabsLLC/Colosseum C:\Colosseum   (si absent ; seul PythonClient sert)
   pip install -e C:\Colosseum\PythonClient
   ```
5. Vérifier : `python -c "import airsim, ultralytics, torch; print(airsim.__version__, torch.cuda.is_available())"` → `1.8.1 True`.

## Lancer la démonstration (manuelle)

1. `9_tout_arreter.bat` (ferme les Python et terminaux restés ouverts ; AirSimNH n'est pas fermé).
2. `0_nh_ville.bat` puis **attendre ~1 min** que la ville soit chargée.
3. `0_nh_trafic_boucle.bat` (7 voitures, dont 6 Car_01 grises).
4. `0_nh_pilote_main.bat` → fenêtre du pilote (image de la caméra de suivi).
5. **DECOLLER (T)** → attendre 12 m → **cliquer sur une voiture grise** encadrée → le drone la suit à 20 m derrière.
6. **RETOUR AU DEPART (R)** → monte à 28 m, revient, se pose. Puis fermer la fenêtre, `9_tout_arreter.bat`.

Si la voiture est perdue (état **PERDUE**), le drone reste en vol stationnaire : recliquer sur la voiture.
Journal de la session : `logs\pilote_nh.log` ; journal de vol détaillé : `pilote_vols\pilote_<date>\journal.csv`.

## Refaire les mesures

```
2_serie_essais.bat ma_serie        (AirSimNH lancé, rien d'autre ; ~25 min ; 6 essais de 120 s)
```
Pour une mesure rapide devant un jury : `3_mesure_directe.bat [voiture]` (1 essai de 120 s puis les métriques, ~4 min).

Le drone rejoint chaque voiture grise, la suit 120 s, revient se poser. À la fin : `logs\bilan_ma_serie.txt`
(`bilan_essais.py`) et `logs\evaluation_ma_serie.csv` (`evaluation_series.py` : champ, bonne voiture, distance,
collisions, jerk, feuillage, par scénario). La vérité terrain est `logs\ma_serie\trafic_verite.csv`.
Comparer à `resultats\` (séries du 09/12/2026). **6 essais ne suffisent pas pour comparer deux réglages** :
la même version a donné 87 % puis 58 % à 18 m ; viser ≥ 12 essais.

## Où lire le code

| Fichier | Rôle |
|---|---|
| `pilote_interactif.py` | **point d'entrée** : IHM OpenCV (fil 1) + fil pilote (images → YOLO → pistes → commande), mode `--essai` |
| `suivi_cible.py` | filtre de Kalman, banque de pistes, PID, constantes de suivi |
| `perception.py` | caméra sténopé : pixel + profondeur ↔ position monde |
| `securite_profondeur.py` | lecture LiDAR, freinage (option `--freinage-seul`) |
| `planificateur.py` | `atterrir_proprement` (utilisé à la fermeture) ; A* (non utilisé en démo) |
| `trafic_boucle.py` | trafic (circuits, carrefours réservés, stop), écrit `trafic_verite.csv` |
| `bilan_essais.py`, `evaluation_series.py` | mesures après une série |
| `reglages_graphiques.py` | baisse ombres/végétation (non utilisé par défaut ; à déclarer si utilisé) |

Options utiles de `pilote_interactif.py` : `--hauteur` (12), `--distance` (20), `--modele` (yolo26s.pt),
`--sans-evitement`, `--freinage-seul`, `--essai NOM --duree-essai 120 --essai-retour`.

## Les 5 choses à savoir avant de toucher à quoi que ce soit

1. **Un seul client par processus, et AirSimNH doit être chargé avant tout script** (sinon `WSAECONNREFUSED` /
   `Retry connection over the limit`). Si le simulateur plante : `9_tout_arreter.bat`, relancer `0_nh_ville.bat`.
2. **Tout est réglé pour AirSimNH** : nœuds des rues et circuits (`trafic_boucle.py`), point de départ
   (−6,75 ; −100), `DECALAGE_CAP` de Car_01 (−90°). Un autre environnement demande de les refaire.
3. **Ne pas réactiver la montée devant les branches** sans une série d'au moins 12 essais : toutes les variantes
   mesurées font perdre la voiture (41–44 %, 27 % à 25 m).
4. **Les résultats varient beaucoup d'une série à l'autre** : comparez des configurations sur ≥ 12 essais, avec
   `evaluation_series.py`, jamais sur une impression visuelle.
5. **`settings.json` fait partie du code** : la caméra « suivi » est fixe (nacelle retirée, sinon le lacet de la
   caméra traîne jusqu'à 59°). Après toute modification, relancer AirSimNH.

## Publier ce dépôt sur GitHub

```
cd C:\SkyTrack\depot_github\sky-track
git init
git add .
git commit -m "Sky Track : version de démonstration du 09/12/2026 (v14, 12 m)"
git branch -M main
git remote add origin https://github.com/<compte>/sky-track.git
git push -u origin main
```
