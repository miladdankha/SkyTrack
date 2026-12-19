# ============================================================
# suivi_cible.py : le drone suit un véhicule (asservissement visuel, phase 4).
#
# Chaque cycle (environ 2 à 3 par seconde) :
#   1. Caméra "suivi" (inclinée de 25° vers le bas) -> image couleur + profondeur. Elle est lue en continu par un FIL
#      séparé (sa propre connexion AirSim) : pendant qu'on analyse l'image n, l'image n+1 est déjà en cours de rendu.
#   2. YOLO détecte les véhicules ; position 3D, classe et « empreinte de couleur » (histogramme HSV) de chacun.
#   3. FILTRE DE KALMAN : estime la position ET la vitesse de la cible. Il choisit parmi les
#      véhicules détectés celui qui colle à sa prédiction, et prédit où est la cible quand
#      elle disparaît derrière un arbre ou un bâtiment.
#   4. CONTRÔLEUR en cascade (boucle externe = nos PID, boucle interne = pilote d'AirSim) :
#        - LACET     : PID sur l'angle entre le cap du drone et la cible (la garde au centre) ;
#        - DISTANCE  : PID sur l'écart à la distance de suivi + vitesse de la cible (anticipation) ;
#        - ALTITUDE  : PID sur l'écart à la hauteur de vol.
#      Les ordres sont des vitesses (limitées en accélération pour un vol fluide).
#   5. Sécurité : le drone s'arrête s'il va entrer dans une zone interdite de la carte.
#
# Apparence (idée reprise du projet SkyTrackVision, déjà utilisée dans pilote_interactif.py) :
#   - la piste de la cible n'accepte qu'une détection de MÊME COULEUR ;
#   - un relais vers un autre véhicule exige même couleur ET même famille (voiture / moto / bus-camion) ;
#   - près de la position prévue de la cible, une détection YOLO peu sûre (confiance 0,10 à 0,25) est acceptée si elle a
#     l'apparence de la cible (le véhicule suivi « clignote » dans YOLO quand il roule).
# Version précédente conservée dans suivi_cible_avant_apparence.py.
#
# États : ACQUISITION (cherche la cible) -> SUIVI (vue récemment) -> OCCLUSION (cachée,
# on la suit par prédiction) -> PERDUE (cachée depuis longtemps) -> ABANDON.
#
# ATTENTION : cette version n'évite PAS les obstacles absents de la carte (arbres fins,
# objets nouveaux). C'est l'objet de la phase 5.
#
# Utilisation (CityEnviron lancé) :
#   Terminal A : python suivi_cible.py
#   Terminal B : python cible_scriptee.py --vitesse 4 --duree 30     (Entrée quand A dit "En attente")
# ============================================================

import argparse
import csv
import datetime
import math
import os
import shutil
import queue
import sys
import threading
import time

import numpy as np

import perception as pc

# --- Réglages de la caméra (doivent correspondre à settings.json) ---
NOM_CAMERA = "suivi"
INCLINAISON = 25.0                    # inclinaison vers le bas = - "Pitch" de settings.json
DECALAGE_CAMERA_SUIVI = np.array([1.0, 0.0, -0.1])   # position de la caméra "suivi" sur le drone (X, Y, Z de settings.json)
pc.DECALAGE_CAMERA = DECALAGE_CAMERA_SUIVI

# --- Réglages du suivi ---
DISTANCE_SUIVI = 20.0                 # distance horizontale à garder avec la cible (m)
HAUTEUR_VOL = 12.0                    # hauteur de vol au-dessus du départ (m)
VITESSE_MAX = 6.0                     # vitesse horizontale maximale (m/s)
VITESSE_RECUL = 5.0                   # vitesse maximale de recul (m/s) : doit pouvoir suivre une cible qui revient vers le drone
VITESSE_VERTICALE_MAX = 2.0
ACCELERATION_MAX = 3.0                # limite d'accélération horizontale (m/s²) : fluidité
ACCELERATION_VERT_MAX = 2.0
TAUX_LACET_MAX = 60.0                 # vitesse de rotation maximale (°/s)
RAYON_ACQUISITION_EXACT = 3.5         # un véhicule à moins de 3,5 m de la position indiquée est la cible (m)
RAYON_ACQUISITION = 15.0              # un véhicule en mouvement n'est accepté qu'à moins de 15 m de la position indiquée
T_SUIVI_OK = 1.2                      # vue depuis moins de 1,2 s : état SUIVI
T_OCCLUSION = 6.0                     # cachée depuis moins de 6 s : état OCCLUSION
T_ABANDON = 20.0                      # cachée depuis plus de 20 s : on abandonne
VITESSE_PLAUSIBLE = 8.0              # une cible ne roule pas plus vite (m/s) : au-delà, la vitesse estimée est fausse
SEUIL_MAHALANOBIS = 9.2               # seuil d'association (99 % pour 2 degrés de liberté)
ECRETAGE = 3.0                        # une mesure ne peut pas corriger l'estimation de plus de 3 écarts-types
REJETS_AVANT_RECUPERATION = 3         # cycles consécutifs de détections toutes refusées avant de réessayer
CLASSES_COCO = [2, 3, 5, 7]           # voiture, moto, bus, camion
MODELE = "yolo26n.pt"
SEUIL_CONFIANCE = 0.25
DUREE_COMMANDE = 0.8                  # durée de validité de chaque ordre de vitesse (s)
FICHIER_VERITE = "cible_verite.csv"
FICHIER_CARTE = "carte_voxels.npy"


def angle_normalise(a):
    """Ramène un angle (radians) dans l'intervalle [-pi, pi]."""
    return (a + math.pi) % (2 * math.pi) - math.pi


# ------------------------------------------------------------
# Régulateur PID
# ------------------------------------------------------------
class PID:
    """Régulateur Proportionnel-Intégral-Dérivé.
    sortie = kp * erreur + ki * (somme des erreurs) + kd * (variation de l'erreur)."""

    def __init__(self, kp, ki, kd, limite_sortie, limite_integrale=None):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.limite_sortie = limite_sortie
        self.limite_integrale = limite_integrale if limite_integrale is not None else limite_sortie
        self.reinitialiser()

    def reinitialiser(self):
        self.integrale = 0.0
        self.derniere_erreur = None
        self.derivee = 0.0

    def calculer(self, erreur, dt):
        # Intégrale limitée (anti-emballement) : elle ne grossit pas indéfiniment
        self.integrale = float(np.clip(self.integrale + erreur * dt, -self.limite_integrale,
                                       self.limite_integrale))
        if self.derniere_erreur is not None and dt > 1e-3:
            brute = (erreur - self.derniere_erreur) / dt
            self.derivee = 0.5 * self.derivee + 0.5 * brute           # filtre passe-bas : moins de bruit
        self.derniere_erreur = erreur
        sortie = self.kp * erreur + self.ki * self.integrale + self.kd * self.derivee
        return float(np.clip(sortie, -self.limite_sortie, self.limite_sortie))


# ------------------------------------------------------------
# Filtre de Kalman : position et vitesse de la cible (Nord, Est)
# ------------------------------------------------------------
class FiltreKalman:
    """État x = [Nord, Est, vitesse Nord, vitesse Est]. Modèle : la cible garde sa vitesse, avec
    une incertitude d'accélération (sigma_acc) qui laisse la cible accélérer, freiner ou tourner.
    - predire(t) : fait avancer l'estimation dans le temps (même sans mesure) ;
    - mettre_a_jour(...) : corrige l'estimation avec une position mesurée, en pesant mesure
      et prédiction selon leur incertitude."""

    def __init__(self, sigma_acc=2.5):
        self.sigma_acc = sigma_acc
        self.vitesse_plausible = None                 # None : VITESSE_PLAUSIBLE ; un piéton peut recevoir une limite plus basse
        self.x = np.zeros(4)
        self.P = np.eye(4)
        self.t = None

    def initialiser(self, t, position, sigma_pos, vitesse=None, sigma_vit=3.0):
        v = np.zeros(2) if vitesse is None else np.asarray(vitesse, dtype=float)
        self.x = np.array([position[0], position[1], v[0], v[1]])
        self.P = np.diag([sigma_pos ** 2, sigma_pos ** 2, sigma_vit ** 2, sigma_vit ** 2])   # vitesse mal connue
        self.t = t

    def predire(self, t):
        dt = max(0.0, t - self.t)
        self.t = t
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.sigma_acc ** 2
        Q = q * np.array([[dt ** 4 / 4, 0, dt ** 3 / 2, 0],
                          [0, dt ** 4 / 4, 0, dt ** 3 / 2],
                          [dt ** 3 / 2, 0, dt ** 2, 0],
                          [0, dt ** 3 / 2, 0, dt ** 2]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.verifier_vitesse()

    def _innovation(self, mesure, sigma):
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        y = np.asarray(mesure) - H @ self.x
        S = H @ self.P @ H.T + np.eye(2) * sigma ** 2
        return H, y, S

    def mahalanobis2(self, mesure, sigma):
        """Carré de la distance statistique entre la mesure et la prédiction (en "écarts-types")."""
        _, y, S = self._innovation(mesure, sigma)
        return float(y @ np.linalg.solve(S, y))

    def mettre_a_jour(self, mesure, sigma):
        H, y, S = self._innovation(mesure, sigma)
        # Robustesse : une mesure aberrante (boîte décalée, profondeur du décor...) ne doit pas
        # entraîner l'estimation : on limite la correction à ECRETAGE écarts-types.
        distance = math.sqrt(max(0.0, float(y @ np.linalg.solve(S, y))))
        if distance > ECRETAGE:
            y = y * (ECRETAGE / distance)
        K = self.P @ H.T @ np.linalg.inv(S)                           # gain de Kalman
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P
        self.verifier_vitesse()

    def verifier_vitesse(self):
        """Garde-fou : une vitesse impossible (> VITESSE_PLAUSIBLE) ou un filtre devenu "sourd" (incertitude de
        vitesse quasi nulle) sont remis à zéro / rouverts, pour que les mesures suivantes puissent corriger."""
        limite = VITESSE_PLAUSIBLE if self.vitesse_plausible is None else min(self.vitesse_plausible, VITESSE_PLAUSIBLE)
        if not np.all(np.isfinite(self.x)) or float(np.linalg.norm(self.x[2:])) > limite:
            self.x[2:] = 0.0
            self.P[2:, 2:] = np.eye(2) * 3.0 ** 2
        self.P[2, 2] = max(self.P[2, 2], 0.5 ** 2)
        self.P[3, 3] = max(self.P[3, 3], 0.5 ** 2)

    @property
    def position(self):
        return self.x[:2]

    @property
    def vitesse(self):
        return self.x[2:]

    def ecart_type_position(self):
        return math.sqrt(max(0.0, np.trace(self.P[:2, :2]) / 2))


def sigma_mesure(distance):
    """Incertitude (m) d'une position mesurée : environ 5 % de la distance (écart observé : 1,2 m à 25 m)."""
    return max(0.6, 0.05 * distance)


def signature_apparence(image, boite):
    """« Empreinte » de couleur d'un véhicule : histogramme HSV (6 teintes x 3 saturations x 6 luminosités) du centre de sa
    boîte, lissé pour qu'un véhicule un peu plus ou moins éclairé ne change pas de case. Image BGR. None si boîte trop petite."""
    import cv2
    x1, y1, x2, y2 = boite
    h_i, w_i = image.shape[:2]
    w, h = x2 - x1, y2 - y1
    xa, xb = int(max(0, x1 + 0.2 * w)), int(min(w_i, x2 - 0.2 * w))
    ya, yb = int(max(0, y1 + 0.2 * h)), int(min(h_i, y2 - 0.2 * h))
    if xb - xa < 3 or yb - ya < 3:
        return None
    hsv = cv2.cvtColor(np.ascontiguousarray(image[ya:yb, xa:xb]), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [6, 3, 6], [0, 180, 0, 256, 0, 256]).flatten().astype(np.float32)
    h3 = hist.reshape(6, 3, 6)
    for axe in (2, 1):
        p = np.concatenate((np.take(h3, [0], axis=axe), h3, np.take(h3, [-1], axis=axe)), axis=axe)
        h3 = 0.25 * np.take(p, range(0, h3.shape[axe]), axis=axe) + 0.5 * h3 + 0.25 * np.take(p, range(2, h3.shape[axe] + 2), axis=axe)
    hist = h3.flatten().astype(np.float32)
    total = float(hist.sum())
    return None if total <= 0 else hist / total


def distance_apparence(a, b):
    """Distance de Bhattacharyya entre deux empreintes (0 = même couleur, 1 = rien en commun).
    Empreinte inconnue -> 0 : pas de veto sans information."""
    if a is None or b is None:
        return 0.0
    import cv2
    return float(cv2.compareHist(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32), cv2.HISTCMP_BHATTACHARYYA))


def famille_piste(piste):
    """Famille majoritaire (voiture / moto / lourd) des détections d'une piste, ou None si trop peu de votes."""
    votes = getattr(piste, "votes_classe", None)
    if not votes or sum(votes.values()) < VOTES_CLASSE_MIN:
        return None
    return max(votes, key=votes.get)


def familles_compatibles(p, q):
    """Deux pistes peuvent être le même véhicule si leurs familles sont égales (ou inconnues)."""
    a, b = famille_piste(p), famille_piste(q)
    return a is None or b is None or a == b


# ------------------------------------------------------------
# Pistes : un filtre de Kalman PAR véhicule (cible ET autres voitures)
# ------------------------------------------------------------
PORTE_REPRISE_BASE = 6.0                # reprise de la cible cachée : rayon de départ autour de la position prévue (m)
PORTE_REPRISE_PAR_S = 2.0             # ... qui grandit de 2 m par seconde de disparition
DUREE_MEMOIRE_GAREES = 120.0           # une voiture garée repérée reste mémorisée 2 minutes (s)
RAYON_GAREE = 2.5                     # une détection à moins de 2,5 m d'une voiture garée connue est cette voiture (m)
T_SUPPRESSION = 8.0                   # une piste (hors cible) non vue depuis 8 s est supprimée
CONFIRMATION = 2                      # nombre de détections pour confirmer une piste
RELAIS_OBS_MIN = 4                    # un relais exige au moins 4 observations (vitesse enfin connue)
RELAIS_ECART_VITESSE = 2.0            # écart de vitesse toléré (m/s) entre la cible et un candidat au relais
VITESSE_ACQUISITION = 1.8             # vitesse minimale (m/s), mesurée sur 2,5 s, d'un véhicule choisi comme cible
VITESSE_ARRET = 1.0                   # en dessous : un véhicule est considéré immobile (m/s)
OBS_MIN_ACQUISITION = 4               # observations nécessaires avant de choisir la cible (sa vitesse doit être connue)
ECART_ARRET_MAX = 2.5                 # une cible arrêtée se trouve à moins de 2,5 m (+15 % de la longueur) du trajet qu'elle suivait (m)
# --- Apparence et classe ---
SEUIL_APPARENCE = 0.55                # distance d'apparence max (Bhattacharyya : 0 = même couleur) entre la cible et SA détection
SEUIL_RELAIS_APPARENCE = 0.45         # plus strict pour un relais : un véhicule d'une autre couleur n'est jamais la cible
VOTES_CLASSE_MIN = 3                  # détections nécessaires avant de croire la famille (classe majoritaire) d'une piste
FAMILLES_CLASSES = {2: "voiture", 3: "moto", 5: "lourd", 7: "lourd"}   # COCO ; bus et camion sont souvent confondus par YOLO
SEUIL_CONFIANCE_CIBLE = 0.10          # près de la position prévue de la cible, confiance YOLO minimale (si même apparence)
RAYON_CONFIANCE_CIBLE = (6.0, 2.0, 16.0)   # zone (m) autour de la prévision : départ, + par seconde d'absence, plafond


class Piste:
    """Un véhicule suivi : son identifiant et son filtre de Kalman."""

    def __init__(self, ident, t, position, sigma):
        self.id = ident
        self.kf = FiltreKalman()
        self.kf.initialiser(t, position, sigma)
        self.t_creation = t
        self.dernier_vu = t
        self.n_obs = 1
        self.historique = [(t, np.array(position, dtype=float))]            # mesures associées (pour la vitesse « brute »)
        self.fiable = None                                            # (instant, position, vitesse) d'une mise à jour cohérente

    @property
    def confirmee(self):
        return self.n_obs >= CONFIRMATION                             # une détection isolée peut être aberrante


class BanquePistes:
    """Suit TOUS les véhicules détectés, pas seulement la cible. C'est ce qui évite de confondre la
    cible avec une autre voiture : chaque détection est attribuée à UNE seule piste (la plus
    vraisemblable), donc une voiture voisine, déjà suivie par sa propre piste, ne peut pas être
    "volée" par la piste de la cible quand celle-ci n'est pas détectée."""

    def __init__(self):
        self.pistes = {}
        self._prochain = 1
        self.garees = []                      # mémoire des voitures garées : [(position, dernier instant)] (pistes supprimées)

    def _proche_garee(self, position, t):
        """Vrai si la position est celle d'une voiture garée déjà repérée (piste supprimée depuis, mais mémorisée)."""
        return any(t - tg < DUREE_MEMOIRE_GAREES and float(np.linalg.norm(position - pg)) < RAYON_GAREE
                   for pg, tg in self.garees)

    def _admissible(self, piste, detection, t, protegee):
        """Point d'extension : une sous-classe peut refuser une attribution (piste, détection) avant tout calcul."""
        return True

    def mettre_a_jour(self, t, pos_drone, detections, protegee=None):
        """Fait avancer toutes les pistes, attribue les détections, crée les nouvelles pistes.
        Renvoie un dictionnaire {identifiant de piste : indice de la détection attribuée}."""
        for p in self.pistes.values():
            p.kf.predire(t)

        # Toutes les attributions possibles (piste, détection) dont le coût statistique est acceptable
        couples = []
        for p in self.pistes.values():
            porte = min(20.0, max(6.0, 3.0 * p.kf.ecart_type_position()))
            cible_cachee = (p.id == protegee and t - p.dernier_vu > 1.0)
            cible_longue = cible_cachee and t - p.dernier_vu > 2.0
            if cible_longue:
                # La cible est cachée depuis plus de 2 s : l'incertitude du filtre gonfle (3 s d'accélération possible = ~10 m) et une voiture
                # voisine finirait par être « reprise » pour la cible. On borne donc la reprise à une zone qui grandit
                # lentement autour de la position prévue d'après sa dernière vitesse fiable.
                if p.fiable is not None:
                    t_f, p_f, v_f = p.fiable
                    attendue_c = p_f + np.clip(v_f, -8.0, 8.0) * (t - t_f)
                else:
                    attendue_c = p.kf.position
                arretee = p.fiable is not None and float(np.linalg.norm(p.fiable[2])) < 1.5 * VITESSE_ARRET
                porte_c = (5.0 + 1.5 * (t - p.dernier_vu)) if arretee else (PORTE_REPRISE_BASE + PORTE_REPRISE_PAR_S * (t - p.dernier_vu))
            for j, d in enumerate(detections):
                if np.linalg.norm(d["pos"][:2] - p.kf.position) > porte:
                    continue
                if cible_longue and np.linalg.norm(d["pos"][:2] - attendue_c) > porte_c:
                    continue                                          # trop loin de là où la cible devrait être
                if cible_cachee and self._proche_garee(d["pos"][:2], t):
                    continue                                          # c'est une voiture garée connue, pas la cible qui réapparaît
                if not self._admissible(p, d, t, protegee):
                    continue                                          # refus de l'appelant (ex. : apparence incompatible)
                sigma = sigma_mesure(np.linalg.norm(d["pos"][:2] - pos_drone[:2]))
                m = p.kf.mahalanobis2(d["pos"][:2], sigma)
                if m < SEUIL_MAHALANOBIS:
                    couples.append((m, p.id, j, sigma))

        # Attribution gloutonne : les couples les plus vraisemblables d'abord, chacun une seule fois
        couples.sort(key=lambda c: c[0])
        pistes_prises, dets_prises, affectation = set(), set(), {}
        for m, pid, j, sigma in couples:
            if pid in pistes_prises or j in dets_prises:
                continue
            pistes_prises.add(pid)
            dets_prises.add(j)
            affectation[pid] = j
            p = self.pistes[pid]
            p.kf.mettre_a_jour(detections[j]["pos"][:2], sigma)
            p.dernier_vu = t
            p.n_obs += 1
            p.historique.append((t, detections[j]["pos"][:2].copy()))
            del p.historique[:-30]
            if m < 4.0:                                               # mesure cohérente : estimation de référence
                p.fiable = (t, p.kf.position.copy(), p.kf.vitesse.copy())

        # Une détection que personne ne réclame devient une nouvelle piste (à confirmer)
        for j, d in enumerate(detections):
            if j not in dets_prises:
                p = Piste(self._prochain, t, d["pos"][:2], sigma_mesure(np.linalg.norm(d["pos"][:2] - pos_drone[:2])))
                self.pistes[p.id] = p
                self._prochain += 1

        # Nettoyage : les pistes anciennes non revues disparaissent (sauf la cible)
        for pid in [pid for pid, p in self.pistes.items() if pid != protegee and t - p.dernier_vu > T_SUPPRESSION]:
            p = self.pistes[pid]
            if p.n_obs >= 4 and float(np.linalg.norm(p.kf.vitesse)) < 1.5 * VITESSE_ARRET:
                self.garees.append((p.kf.position.copy(), t))            # une voiture garée : on se souvient d'où elle est
                del self.garees[:-60]
            del self.pistes[pid]
        return affectation


class BanqueApparence(BanquePistes):
    """BanquePistes qui mémorise pour chaque piste une empreinte de couleur (moyenne glissante) et les familles YOLO vues.
    La piste de la CIBLE n'accepte qu'une détection de même apparence : une voiture d'une autre couleur ne peut plus la « voler »."""

    def __init__(self, seuil_app=SEUIL_APPARENCE):
        super().__init__()
        self.seuil_app = seuil_app
        self.dist_app_cible = float("nan")          # écart d'apparence entre la cible et la détection qui lui est attribuée

    def _admissible(self, piste, detection, t, protegee):
        if piste.id != protegee:
            return True
        return distance_apparence(getattr(piste, "sig", None), detection.get("sig")) <= self.seuil_app

    def mettre_a_jour(self, t, pos_drone, detections, protegee=None):
        avant = set(self.pistes)
        affectation = super().mettre_a_jour(t, pos_drone, detections, protegee)
        det_vers_piste = {j: pid for pid, j in affectation.items()}
        libres = [j for j in range(len(detections)) if j not in det_vers_piste]
        nouvelles = sorted(pid for pid in self.pistes if pid not in avant)       # créées dans l'ordre des détections libres
        det_vers_piste.update(zip(libres, nouvelles))
        self.dist_app_cible = float("nan")
        for j, pid in det_vers_piste.items():
            p, d = self.pistes.get(pid), detections[j]
            if p is None:
                continue
            famille = FAMILLES_CLASSES.get(d.get("classe"))
            if famille is not None and not d.get("faible", False):
                if not hasattr(p, "votes_classe"):
                    p.votes_classe = {}
                p.votes_classe[famille] = p.votes_classe.get(famille, 0) + 1
            sig = d.get("sig")
            if sig is None:
                continue
            ancienne = getattr(p, "sig", None)
            if ancienne is None:
                p.sig = sig
                continue
            ecart = distance_apparence(ancienne, sig)
            if pid == protegee:
                self.dist_app_cible = ecart
            if pid != protegee or ecart < 0.45:                          # l'empreinte de la cible ne dérive pas vers une intruse
                p.sig = 0.85 * ancienne + 0.15 * sig
        return affectation


# ------------------------------------------------------------
# Contrôleur : machine d'états + pistes + PID en cascade
# ------------------------------------------------------------
class ControleurSuivi:
    def __init__(self, hauteur=HAUTEUR_VOL, distance=DISTANCE_SUIVI, vitesse_max=VITESSE_MAX,
                 cible_approx=None):
        self.hauteur, self.distance, self.vitesse_max = hauteur, distance, vitesse_max
        self.cible_approx = None if cible_approx is None else np.array(cible_approx, dtype=float)
        self.banque = BanqueApparence()
        self.cible_id = None
        self.dernier_relais = None                                    # (ancienne piste, nouvelle piste, écart d'apparence) : pour le journal
        self._kf_vide = FiltreKalman()
        self.pid_lacet = PID(kp=1.2, ki=0.0, kd=0.15, limite_sortie=math.radians(TAUX_LACET_MAX))
        self.pid_distance = PID(kp=0.6, ki=0.03, kd=0.0, limite_sortie=vitesse_max, limite_integrale=2.0)
        self.etat = "ACQUISITION"
        self.visible = False
        self.t_precedent = None
        self.vitesse_precedente = np.zeros(3)                         # dernier ordre (pour limiter l'accélération)
        self.taux_precedent = 0.0

    @property
    def kf(self):
        """Filtre de Kalman de la piste de la cible (un filtre vide tant qu'elle n'est pas choisie)."""
        piste = self.banque.pistes.get(self.cible_id)
        return piste.kf if piste is not None else self._kf_vide

    # --- choix de la cible parmi les pistes confirmées ---
    def _piste_initiale(self, pos, R):
        # On suit un véhicule EN MOUVEMENT : une voiture garée (vitesse ~ 0) n'est jamais choisie comme cible.
        # On le PROUVE par une droite ajustée sur ses mesures brutes : une voiture garée, malgré le bruit de
        # mesure (~1 m), ne donne jamais 1,8 m/s sur 2,5 s.
        # 1) Un véhicule confirmé tout près de la position indiquée EST la cible, même s'il n'a pas encore démarré :
        #    la position indiquée est l'endroit exact où elle a été posée.
        if self.cible_approx is not None:
            exacts = [(float(np.linalg.norm(p.kf.position - self.cible_approx)), p)
                      for p in self.banque.pistes.values() if p.confirmee]
            exacts = [x for x in exacts if x[0] < RAYON_ACQUISITION_EXACT]
            if exacts:
                return min(exacts, key=lambda x: x[0])[1]
        # 2) Sinon, un véhicule EN MOUVEMENT (vitesse prouvée sur les mesures brutes)
        confirmees = [p for p in self.banque.pistes.values()
                      if p.confirmee and (self._vitesse_brute(p) or 0.0) >= VITESSE_ACQUISITION]
        if not confirmees:
            return None
        if self.cible_approx is not None:
            proches = [(np.linalg.norm(p.kf.position - self.cible_approx), p) for p in confirmees]
            proches = [x for x in proches if x[0] < RAYON_ACQUISITION]
            return min(proches, key=lambda x: x[0])[1] if proches else None
        def ecart_angulaire(p):                                       # sans indication : le plus proche de l'axe de la caméra
            corps = R.T @ np.array([p.kf.position[0] - pos[0], p.kf.position[1] - pos[1], 0.0])
            return abs(math.atan2(corps[1], corps[0]))
        return min(confirmees, key=ecart_angulaire)

    @staticmethod
    def _vitesse_brute(piste, duree_min=2.5):
        """Vitesse (m/s) obtenue en ajustant une droite sur les mesures brutes des 4 dernières secondes.
        None s'il y a moins de 6 mesures ou moins de 2,5 s d'historique."""
        h = [(t, p) for t, p in piste.historique if t >= piste.historique[-1][0] - 4.0]
        if len(h) < 6 or h[-1][0] - h[0][0] < duree_min:
            return None
        t = np.array([x[0] for x in h])
        p = np.array([x[1] for x in h])
        t = t - t.mean()
        pente = (t[:, None] * (p - p.mean(axis=0))).sum(axis=0) / (t ** 2).sum()
        return float(np.linalg.norm(pente))

    @staticmethod
    def _vitesse_compatible(piste, v_attendue):
        """Un candidat au relais doit avoir été vu assez longtemps pour qu'on connaisse sa vitesse, et
        cette vitesse doit ressembler à celle de la cible. Sinon, une voiture GARÉE (vitesse nulle)
        qui apparaît près de la position prévue serait prise pour la cible (constaté en vol réel)."""
        if piste.n_obs < RELAIS_OBS_MIN:
            return False
        ecart = float(np.linalg.norm(piste.kf.vitesse - v_attendue))
        return ecart < max(RELAIS_ECART_VITESSE, 0.5 * float(np.linalg.norm(v_attendue)))

    @staticmethod
    def _allure_compatible(piste, v_attendue):
        """Après un VIRAGE la direction change mais l'allure (norme de la vitesse) reste à peu près la même :
        un candidat en mouvement, à l'allure voisine de celle de la cible, est accepté quelle que soit sa direction.
        Une voiture garée (allure nulle) reste refusée."""
        if piste.n_obs < RELAIS_OBS_MIN:
            return False
        a_att = float(np.linalg.norm(v_attendue))
        # Une piste toute neuve a une vitesse de Kalman bruitée (une voiture GARÉE y paraît rouler à 3-5 m/s) :
        # on exige une vitesse prouvée par une droite sur les mesures brutes (ControleurSuivi._vitesse_brute).
        a = ControleurSuivi._vitesse_brute(piste)
        if a is None:
            if piste.n_obs < 8:
                return False
            a = float(np.linalg.norm(piste.kf.vitesse))                # piste ancienne : sa vitesse de Kalman est fiable
        if a_att < 2.0 * VITESSE_ARRET:                  # la cible était arrêtée : elle peut repartir à n'importe quelle allure
            return VITESSE_ACQUISITION <= a <= VITESSE_PLAUSIBLE
        return a >= VITESSE_ACQUISITION and abs(a - a_att) < max(1.5, 0.5 * a_att)

    @staticmethod
    def _arret_compatible(piste, piste_cible, t):
        """La cible a pu S'ARRÊTER (feu rouge, fin de trajet) : elle est alors immobile quelque part le long du
        trajet qu'elle suivait. Un candidat immobile, vu assez longtemps, est accepté s'il se trouve à moins de
        ECART_ARRET_MAX du segment [dernière position fiable, position prévue sans arrêt]. Une voiture garée
        loin de ce trajet reste refusée."""
        if piste_cible.fiable is None or piste.n_obs < RELAIS_OBS_MIN:
            return False
        if float(np.linalg.norm(piste.kf.vitesse)) > VITESSE_ARRET:
            return False
        t_f, p_f, v_f = piste_cible.fiable
        fin = p_f + np.clip(v_f, -8.0, 8.0) * (t - t_f)
        segment = fin - p_f
        n2 = float(segment @ segment)
        s = 0.0 if n2 < 1e-9 else float(np.clip((piste.kf.position - p_f) @ segment / n2, 0.0, 1.0))
        # la tolérance croît avec la longueur du trajet prévu : après un virage, l'arrêt n'est plus sur la droite
        return float(np.linalg.norm(piste.kf.position - (p_f + s * segment))) < ECART_ARRET_MAX + 0.15 * math.sqrt(n2)

    @staticmethod
    def _apparence_compatible(piste, piste_cible):
        """Un relais doit être de la MÊME COULEUR et de la même famille (voiture / moto / bus-camion) que la cible.
        Sans information (empreinte ou famille inconnue), on ne refuse pas : comportement d'avant."""
        if not familles_compatibles(piste, piste_cible):
            return False
        return distance_apparence(getattr(piste_cible, "sig", None), getattr(piste, "sig", None)) <= SEUIL_RELAIS_APPARENCE

    def _chercher_relais(self, t, piste_cible):
        """La cible est cachée depuis un moment. Si une NOUVELLE piste confirmée est apparue près de
        l'endroit où elle devrait être, c'est probablement elle (le filtre avait dérivé, ou elle
        a manoeuvré sous un arbre). Les pistes déjà établies avant sa disparition sont d'autres
        véhicules : on les ignore."""
        if piste_cible.fiable is not None:
            t_f, p_f, v_f = piste_cible.fiable
            attendue = p_f + np.clip(v_f, -8.0, 8.0) * (t - t_f)
            porte = min(25.0, 6.0 + 3.0 * (t - t_f))
        else:
            attendue, porte = piste_cible.kf.position, 12.0
        # Vitesse attendue de la cible : celle de sa dernière mise à jour cohérente
        v_attendue = np.clip(piste_cible.fiable[2], -8.0, 8.0) if piste_cible.fiable is not None else piste_cible.kf.vitesse
        candidats = [(np.linalg.norm(p.kf.position - attendue), p) for p in self.banque.pistes.values()
                     if p.id != piste_cible.id and p.confirmee and p.t_creation > piste_cible.dernier_vu
                     and self._allure_compatible(p, v_attendue) and self._apparence_compatible(p, piste_cible)]
        candidats = [x for x in candidats if x[0] < porte]
        # Cible arrêtée : candidats immobiles sur le trajet (la distance à la position prévue n'a plus de sens)
        arretes = [(np.linalg.norm(p.kf.position - piste_cible.fiable[1]), p) for p in self.banque.pistes.values()
                   if piste_cible.fiable is not None and p.id != piste_cible.id and p.confirmee
                   and p.t_creation > piste_cible.dernier_vu and self._arret_compatible(p, piste_cible, t)
                   and self._apparence_compatible(p, piste_cible)]
        candidats += arretes
        return min(candidats, key=lambda x: x[0])[1] if candidats else None

    # --- un cycle de contrôle ---
    def etape(self, t, pos, R, detections, vitesse_drone=None):
        """pos : position du drone ; R : rotation drone -> monde ; detections : liste de dictionnaires
        {"pos": position monde (3,), "conf": ...}. Renvoie les ordres de vol et l'état."""
        dt = 0.3 if self.t_precedent is None else max(0.05, t - self.t_precedent)
        self.t_precedent = t
        lacet = math.atan2(R[1, 0], R[0, 0])
        if vitesse_drone is None:
            vitesse_drone = self.vitesse_precedente
        vd_voulue = float(np.clip(0.7 * (-self.hauteur - pos[2]), -VITESSE_VERTICALE_MAX, VITESSE_VERTICALE_MAX))

        # Toutes les pistes avancent et reçoivent leurs détections (cible et autres véhicules)
        affectation = self.banque.mettre_a_jour(t, pos, detections, protegee=self.cible_id)

        # --- ACQUISITION : vol stationnaire en regardant vers la position indiquée ---
        if self.etat == "ACQUISITION":
            piste = self._piste_initiale(pos, R)
            if piste is None:
                self.visible = False
                taux = 0.0
                if self.cible_approx is not None:
                    rel = self.cible_approx - pos[:2]
                    taux = self.pid_lacet.calculer(angle_normalise(math.atan2(rel[1], rel[0]) - lacet), dt)
                return self._sortie(dt, np.array([0.0, 0.0, vd_voulue]), taux, None, 0.0, 0.0)
            self.cible_id = piste.id
            self.etat = "SUIVI"

        # --- SUIVI / OCCLUSION / PERDUE ---
        piste = self.banque.pistes[self.cible_id]
        sans_mesure = t - piste.dernier_vu
        if sans_mesure >= 1.0:                                        # cible cachée : un relais est-il apparu ?
            relais = self._chercher_relais(t, piste)
            if relais is not None:
                if piste.fiable is not None and self._vitesse_compatible(relais, piste.fiable[2]):   # on garde la vitesse connue
                    relais.kf.x[2:] = np.clip(piste.fiable[2], -8.0, 8.0)
                    relais.kf.P[2:, 2:] = np.eye(2) * 2.0 ** 2
                self.dernier_relais = (piste.id, relais.id,
                                       distance_apparence(getattr(piste, "sig", None), getattr(relais, "sig", None)))
                if getattr(relais, "sig", None) is None and getattr(piste, "sig", None) is not None:
                    relais.sig = piste.sig
                del self.banque.pistes[piste.id]
                self.cible_id = relais.id
                piste = relais
                sans_mesure = t - piste.dernier_vu
        self.visible = self.cible_id in affectation
        if sans_mesure < T_SUIVI_OK:
            self.etat = "SUIVI"
        elif sans_mesure < T_OCCLUSION:
            self.etat = "OCCLUSION"
        elif sans_mesure < T_ABANDON:
            self.etat = "PERDUE"
        else:
            self.etat = "ABANDON"

        p_cible, v_cible = piste.kf.position, piste.kf.vitesse
        rel = p_cible - pos[:2]
        d = max(float(np.linalg.norm(rel)), 0.5)
        los = rel / d                                                  # direction de la cible (unitaire)
        erreur_lacet = angle_normalise(math.atan2(rel[1], rel[0]) - lacet)

        # LACET : PID + anticipation du mouvement angulaire de la cible
        v_rel = v_cible - vitesse_drone[:2]
        taux_ligne_de_visee = (rel[0] * v_rel[1] - rel[1] * v_rel[0]) / d ** 2
        poids = 1.0 if sans_mesure < 2.0 else float(np.clip(1.0 - (sans_mesure - 2.0) / 4.0, 0.0, 1.0))
        taux = self.pid_lacet.calculer(erreur_lacet, dt) + 0.8 * poids * taux_ligne_de_visee

        # DISTANCE : PID + anticipation (vitesse de la cible le long de la ligne de visée)
        if self.etat in ("SUIVI", "OCCLUSION"):
            v_avant = self.pid_distance.calculer(d - self.distance, dt) + poids * float(np.dot(v_cible, los))
            if v_avant > 0:                                           # pas de ruée de côté ; mais RECULER reste toujours permis
                v_avant *= float(np.clip(1.0 - abs(erreur_lacet) / math.radians(70), 0.0, 1.0))
            v_avant = float(np.clip(v_avant, -VITESSE_RECUL, self.vitesse_max))
        else:                                                           # PERDUE : on ne fonce pas à l'aveugle
            v_avant = 0.0
            self.pid_distance.reinitialiser()
        horizontal = v_avant * los
        return self._sortie(dt, np.array([horizontal[0], horizontal[1], vd_voulue]), taux, p_cible,
                            d, math.degrees(erreur_lacet), v_cible)

    def _sortie(self, dt, vitesse_voulue, taux, p_cible, distance, erreur_lacet_deg, v_cible=None):
        # Limite d'accélération : l'ordre ne peut pas changer brutalement (vol fluide, faible jerk)
        delta = vitesse_voulue - self.vitesse_precedente
        delta_h = delta[:2]
        n = float(np.linalg.norm(delta_h))
        if n > ACCELERATION_MAX * dt:
            delta_h = delta_h * (ACCELERATION_MAX * dt / n)
        delta_z = float(np.clip(delta[2], -ACCELERATION_VERT_MAX * dt, ACCELERATION_VERT_MAX * dt))
        vitesse = self.vitesse_precedente + np.array([delta_h[0], delta_h[1], delta_z])
        self.vitesse_precedente = vitesse
        taux = float(np.clip(taux, self.taux_precedent - 2.0 * dt, self.taux_precedent + 2.0 * dt))
        taux = float(np.clip(taux, -math.radians(TAUX_LACET_MAX), math.radians(TAUX_LACET_MAX)))
        self.taux_precedent = taux
        return {"vitesse": vitesse, "taux_lacet_deg": math.degrees(taux), "etat": self.etat,
                "visible": self.visible, "cible": p_cible, "vitesse_cible": v_cible,
                "distance": distance, "erreur_lacet_deg": erreur_lacet_deg}


# ------------------------------------------------------------
# Métriques de suivi (celles demandées par le cahier des charges)
# ------------------------------------------------------------
def calculer_bilan(journal, verite, K, inclinaison=INCLINAISON):
    """journal : liste de dictionnaires (un par cycle). verite : tableau [temps, nord, est] ou None."""
    suivis = [j for j in journal if j["etat"] != "ACQUISITION"]
    if len(suivis) < 3:
        print("Bilan : trop peu de cycles de suivi pour calculer des métriques.")
        return
    duree = suivis[-1]["t"] - suivis[0]["t"]
    print(f"\n=== BILAN DU SUIVI ({duree:.0f} s, {len(suivis)} cycles) ===")
    vus = sum(1 for j in suivis if j["visible"])
    print(f"Cible détectée par YOLO : {100 * vus / len(suivis):.0f} % des cycles")
    etats = {}
    for j in suivis:
        etats[j["etat"]] = etats.get(j["etat"], 0) + 1
    print("Répartition des états :", ", ".join(f"{e} {100 * n / len(suivis):.0f} %" for e, n in etats.items()))

    # Fluidité : jerk de la commande (dérivée seconde de la vitesse commandée)
    t = np.array([j["t"] for j in suivis])
    v = np.array([j["commande"] for j in suivis])
    if len(t) >= 4:
        a = np.diff(v, axis=0) / np.diff(t)[:, None]
        jerk = np.diff(a, axis=0) / np.diff(t[1:])[:, None]
        print(f"Fluidité : jerk de la commande {np.sqrt((jerk ** 2).sum(axis=1).mean()):.1f} m/s³ (RMS) ; "
              f"accélération maximale {np.linalg.norm(a, axis=1).max():.1f} m/s²")
    print(f"Collisions : {sum(1 for j in journal if j.get('collision'))}")

    if verite is None or len(verite) < 2:
        print("Pas de vérité terrain (cible_verite.csv) : distance et visibilité réelles non calculées.")
        return
    tv, nv, ev_ = verite[:, 0], verite[:, 1], verite[:, 2]
    lignes = []
    for j in suivis:
        if tv[0] <= j["t"] <= tv[-1]:
            cible_vraie = np.array([np.interp(j["t"], tv, nv), np.interp(j["t"], tv, ev_), j["sol_z"]])
            lignes.append((j, cible_vraie))
    if not lignes:
        print("La vérité terrain ne recouvre pas le vol (fichier d'une ancienne session ?).")
        return
    distances = [float(np.linalg.norm(c[:2] - j["pos"][:2])) for j, c in lignes]
    erreurs_kf = [float(np.linalg.norm(j["cible_estimee"] - c[:2])) for j, c in lignes if j["cible_estimee"] is not None]
    dans_champ = 0
    for j, c in lignes:
        r = pc.monde_vers_pixel(c, K, j["pos"], j["R"], inclinaison, j.get("rot_cam"))
        if r is not None and 0 <= r[0] <= 2 * K[0, 2] and 0 <= r[1] <= 2 * K[1, 2]:
            dans_champ += 1
    print(f"Vérité terrain ({len(lignes)} cycles comparés) :")
    print(f"  cible dans le champ de la caméra : {100 * dans_champ / len(lignes):.0f} % du temps")
    print(f"  distance réelle au véhicule : moyenne {np.mean(distances):.1f} m, écart-type {np.std(distances):.1f} m "
          f"(consigne {DISTANCE_SUIVI:.0f} m)")
    if erreurs_kf:
        print(f"  erreur d'estimation du filtre de Kalman : moyenne {np.mean(erreurs_kf):.1f} m, "
              f"maximum {np.max(erreurs_kf):.1f} m")


# ------------------------------------------------------------
# Boucle de vol
# ------------------------------------------------------------
def lire_rotation_camera(client, airsim, R):
    """Orientation réelle de la caméra "suivi" dans le monde (elle peut être stabilisée par une nacelle
    qui compense l'inclinaison du drone), convertie en rotation caméra -> drone. None si indisponible."""
    try:
        q = client.simGetCameraInfo(NOM_CAMERA).pose.orientation
        Rc = pc.rotation_depuis_quaternion(q.w_val, q.x_val, q.y_val, q.z_val)
    except Exception:
        return None
    return pc.rotation_camera_mesuree(R, Rc, INCLINAISON)


def angles(M):
    """(lacet, tangage, roulis) en degrés d'une matrice de rotation."""
    return (math.degrees(math.atan2(M[1, 0], M[0, 0])), math.degrees(-math.asin(float(np.clip(M[2, 0], -1.0, 1.0)))),
            math.degrees(math.atan2(M[2, 1], M[2, 2])))


def lire_images(client, airsim, avec_front=False):
    """Couleur + profondeur de la caméra "suivi". avec_front=True ajoute la profondeur de la caméra "front" (un rendu de plus,
    donc un cycle plus long) : la sécurité anti-obstacle utilise désormais le LiDAR, qui voit aussi les volumes de collision."""
    demandes = [
        airsim.ImageRequest(NOM_CAMERA, airsim.ImageType.Scene, False, False),
        airsim.ImageRequest(NOM_CAMERA, airsim.ImageType.DepthPlanar, True),
    ]
    if avec_front:
        demandes.append(airsim.ImageRequest("front", airsim.ImageType.DepthPlanar, True))   # profondeur horizontale
    reps = client.simGetImages(demandes)
    couleur = np.frombuffer(reps[0].image_data_uint8, dtype=np.uint8).reshape(reps[0].height, reps[0].width, 3).copy()
    profondeur = np.array(reps[1].image_data_float, dtype=np.float32).reshape(reps[1].height, reps[1].width)
    profondeur_front = None
    if avec_front:
        try:
            profondeur_front = np.array(reps[2].image_data_float, dtype=np.float32).reshape(reps[2].height, reps[2].width)
        except Exception:
            profondeur_front = None
    return couleur, profondeur, profondeur_front


def extraire_detections(resultat, couleur, profondeur, K, pos, R, rot_cam, controleur, t):
    """Résultat YOLO -> liste de détections {pos, conf, boite, classe, sig}.
    - confiance >= SEUIL_CONFIANCE : toujours gardée ;
    - confiance plus faible (dès SEUIL_CONFIANCE_CIBLE) : gardée SEULEMENT près de la position prévue de la cible, avec la
      même apparence et une famille compatible ; au plus une, et seulement si aucune détection normale n'est déjà là.
    Renvoie (détections, boîtes de confiance normale sans distance)."""
    taille = (couleur.shape[1], couleur.shape[0])
    piste_c = controleur.banque.pistes.get(controleur.cible_id) if controleur.cible_id is not None else None
    sig_c = getattr(piste_c, "sig", None) if piste_c is not None else None
    seuil_app = getattr(controleur.banque, "seuil_app", SEUIL_APPARENCE)
    if sig_c is not None:
        absence = max(0.0, t - piste_c.dernier_vu)
        attendue = piste_c.kf.position + piste_c.kf.vitesse * max(0.0, t - piste_c.kf.t)
        r0, r1, rmax = RAYON_CONFIANCE_CIBLE
        rayon = min(r0 + r1 * absence, rmax)
        famille_c = famille_piste(piste_c)
    boites = resultat.boxes.xyxy.tolist()
    confs = resultat.boxes.conf.tolist()
    cls = getattr(resultat.boxes, "cls", None)
    classes = cls.tolist() if cls is not None else [2] * len(confs)
    detections, faibles, sans_distance = [], [], []
    for boite, conf, classe in zip(boites, confs, classes):
        faible = conf < SEUIL_CONFIANCE
        if faible and sig_c is None:
            continue
        x1, y1, x2, y2 = boite
        dist = pc.profondeur_boite(profondeur, boite, taille)
        if dist is None:
            if not faible:
                sans_distance.append(boite)
            continue
        u, v = (x1 + x2) / 2, y1 + 0.65 * (y2 - y1)
        det = {"pos": pc.position_monde(u, v, dist, K, pos, R, INCLINAISON, rot_cam), "conf": conf, "boite": boite,
               "classe": int(classe), "sig": signature_apparence(couleur, boite)}
        if not faible:
            detections.append(det)
            continue
        ecart = float(np.linalg.norm(det["pos"][:2] - attendue))
        famille = FAMILLES_CLASSES.get(int(classe))
        if (ecart <= rayon and det["sig"] is not None and distance_apparence(sig_c, det["sig"]) <= seuil_app
                and (famille_c is None or famille is None or famille == famille_c)):
            faibles.append((ecart, det))
    if faibles:
        _, det = min(faibles, key=lambda e: e[0])
        if all(float(np.linalg.norm(d["pos"][:2] - det["pos"][:2])) > 3.5 for d in detections):
            det["faible"] = True
            detections.append(det)
    return detections, sans_distance


class Capteur(threading.Thread):
    """Lit en continu images + pose avec SA PROPRE connexion AirSim (le client AirSim ne doit pas être partagé entre
    deux fils). Pendant que la boucle principale analyse l'image n, l'image n+1 est déjà en cours de rendu."""

    def __init__(self, airsim, avec_front):
        super().__init__(name="capteur", daemon=True)
        self.airsim, self.avec_front = airsim, avec_front
        self.condition = threading.Condition()
        self.dernier, self.numero, self.erreur = None, 0, None
        self.arret = threading.Event()

    def run(self):
        try:
            client = self.airsim.MultirotorClient()
            client.confirmConnection()
        except Exception as erreur:
            self.erreur = erreur
            return
        while not self.arret.is_set():
            try:
                t0 = time.time()
                couleur, profondeur, front = lire_images(client, self.airsim, self.avec_front)
                t_image = time.time()
                pose = client.simGetVehiclePose()
                q, p = pose.orientation, pose.position
                pos = np.array([p.x_val, p.y_val, p.z_val])
                R = pc.rotation_depuis_quaternion(q.w_val, q.x_val, q.y_val, q.z_val)
                rot_cam = lire_rotation_camera(client, self.airsim, R)
                with self.condition:
                    self.dernier = (couleur, profondeur, front, pos, R, rot_cam, t0, t_image)
                    self.numero += 1
                    self.erreur = None
                    self.condition.notify_all()
            except Exception as erreur:
                self.erreur = erreur
                time.sleep(0.2)

    def prendre(self, apres, delai=3.0):
        """Renvoie (numéro, mesure) de la première capture plus récente que « apres »."""
        with self.condition:
            if not self.condition.wait_for(lambda: self.numero > apres, timeout=delai):
                raise TimeoutError(f"plus d'image du capteur ({self.erreur})")
            return self.numero, self.dernier


DOSSIER_VOLS = "suivi_vols"             # chaque vol est archivé dans suivi_vols\vol_AAAAMMJJ_HHMMSS[_étiquette]\
SOUS_DOSSIER_IMAGES = "images"


class Tee:
    """Écrit tout ce qui s'affiche dans le terminal AUSSI dans un fichier (bilan.txt de l'archive du vol)."""

    def __init__(self, flux, fichier):
        self._flux, self._fichier = flux, fichier

    def write(self, texte):
        self._flux.write(texte)
        try:
            self._fichier.write(texte)
        except ValueError:                                                # fichier déjà fermé
            pass

    def flush(self):
        self._flux.flush()
        try:
            self._fichier.flush()
        except ValueError:
            pass

    def __getattr__(self, nom):                                           # encodage, isatty... : ceux du terminal
        return getattr(self._flux, nom)
HAUTEUR_CENTRE_VOITURE = 0.7            # le centre d'une voiture est ~0,7 m au-dessus du sol (pour les marqueurs)


def lire_verite_vivante(chemin, debut_run):
    """Relit la vérité terrain pendant que cible_scriptee.py l'écrit. Renvoie le tableau [temps, nord, est]
    ou None (fichier absent, ligne en cours d'écriture, ou fichier ANCIEN datant d'avant ce vol)."""
    # Le fichier est écrit par blocs : sa dernière ligne peut être coupée en deux. On l'ignore toujours.
    try:
        with open(chemin, encoding="utf-8") as fichier:
            lignes = fichier.read().split("\n")[1:-1]               # sans l'en-tête ni la dernière ligne (peut-être partielle)
        donnees = np.array([[float(x) for x in ligne.split(",")[:3]] for ligne in lignes if ligne.count(",") >= 2])
    except (OSError, ValueError):
        return None
    if donnees.ndim != 2 or donnees.shape[0] < 2 or donnees[-1, 0] < debut_run:
        return None
    return donnees


def marqueur(cv2, image, point_monde, K, pos, R, couleur_bgr, etiquette, sol_z, rot_cam=None):
    """Dessine où un point du monde (Nord, Est) apparaît dans l'image ; sur le bord si hors champ.
    Renvoie (u, v) ou None si le point est derrière la caméra."""
    p = pc.monde_vers_pixel(np.array([point_monde[0], point_monde[1], sol_z - HAUTEUR_CENTRE_VOITURE]),
                            K, pos, R, INCLINAISON, rot_cam)
    if p is None:
        return None
    u, v = p[0], p[1]
    h, l = image.shape[:2]
    dedans = 0 <= u < l and 0 <= v < h
    ux, vx = int(min(max(u, 6), l - 7)), int(min(max(v, 6), h - 7))
    cv2.circle(image, (ux, vx), 9, couleur_bgr, 2)
    cv2.putText(image, etiquette + ("" if dedans else " (hors champ)"), (ux + 12, vx + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, couleur_bgr, 1, cv2.LINE_AA)
    return (u, v)


def calibrer_lacet(client, airsim):
    """Vérifie le sens de rotation de la commande de vitesse de lacet : un ordre positif doit
    faire tourner le drone vers la droite (sens horaire). Renvoie +1 ou -1 (le signe à appliquer)."""
    def cap():
        q = client.simGetVehiclePose().orientation
        R = pc.rotation_depuis_quaternion(q.w_val, q.x_val, q.y_val, q.z_val)
        return math.atan2(R[1, 0], R[0, 0])
    avant = cap()
    client.moveByVelocityAsync(0, 0, 0, 1.5, yaw_mode=airsim.YawMode(True, 30.0))
    time.sleep(1.2)
    delta = math.degrees(angle_normalise(cap() - avant))
    client.hoverAsync().join()
    if abs(delta) < 5:
        print(f"  Calibrage du lacet : rotation trop faible ({delta:.1f}°), signe + supposé.")
        return 1.0
    signe = 1.0 if delta > 0 else -1.0
    print(f"  Calibrage du lacet : +30°/s a donné {delta:+.0f}° -> signe {'+' if signe > 0 else '-'}")
    return signe


def main():
    parser = argparse.ArgumentParser(description="Suivi visuel d'un véhicule")
    parser.add_argument("--cible-approx", nargs=2, type=float, default=[25.0, -15.0], metavar=("NORD", "EST"),
                        help="position approximative de la cible au départ (Nord, Est, en m)")
    parser.add_argument("--hauteur", type=float, default=HAUTEUR_VOL, help="hauteur de vol (m)")
    parser.add_argument("--distance", type=float, default=DISTANCE_SUIVI, help="distance de suivi (m)")
    parser.add_argument("--vitesse-max", type=float, default=VITESSE_MAX, help="vitesse maximale (m/s)")
    parser.add_argument("--duree", type=float, default=40.0, help="durée maximale du suivi après acquisition (s)")
    parser.add_argument("--attente", type=float, default=60.0, help="attente maximale de la cible (s)")
    parser.add_argument("--sans-securite", action="store_true", help="désactive l'arrêt devant les zones interdites")
    parser.add_argument("--sans-images", action="store_true",
                        help="n'enregistre pas les images annotées de chaque cycle (archive du vol)")
    parser.add_argument("--etiquette", default="",
                        help="nom du vol, ajouté au nom du dossier d'archive (ex. virage_4)")
    parser.add_argument("--sans-evitement", action="store_true",
                        help="désactive la sécurité par la caméra de profondeur (ralentit/arrête le drone devant un obstacle)")
    parser.add_argument("--profondeur-front", action="store_true",
                        help="ajoute la caméra de profondeur « front » au LiDAR pour la sécurité anti-obstacle (cycle plus long)")
    parser.add_argument("--depart-drone", nargs=2, type=float, default=None, metavar=("NORD", "EST"),
                        help="téléporte le drone à ce point avant le décollage (tests sur un autre site que le point de départ)")
    parser.add_argument("--sequentiel", action="store_true",
                        help="lit l'image dans la boucle principale, sans fil caméra (comportement d'avant, pour comparer)")
    args = parser.parse_args()

    # Archive de CE vol : journal, vérité terrain, images annotées et texte du terminal. Rien n'est écrasé.
    nom_vol = datetime.datetime.now().strftime("vol_%Y%m%d_%H%M%S") + (f"_{args.etiquette}" if args.etiquette else "")
    dossier_vol = os.path.join(DOSSIER_VOLS, nom_vol)
    dossier_images = os.path.join(dossier_vol, SOUS_DOSSIER_IMAGES)
    os.makedirs(dossier_vol, exist_ok=True)
    sys.stdout = Tee(sys.stdout, open(os.path.join(dossier_vol, "bilan.txt"), "w", encoding="utf-8"))
    print(f"Archive de ce vol : {dossier_vol}")
    t_lancement = time.time()

    import airsim
    import cv2
    import torch
    from ultralytics import YOLO
    import planificateur as pl
    import securite_profondeur as sec

    appareil = 0 if torch.cuda.is_available() else "cpu"
    modele = YOLO(MODELE)

    # Carte pour la sécurité (zones interdites connues)
    navigation = origine_nav = None
    if not args.sans_securite and os.path.exists(FICHIER_CARTE):
        navigation, origine_nav = pl.preparer_navigation(np.load(FICHIER_CARTE))
        print("Sécurité par la carte : activée")
    else:
        print("Sécurité par la carte : DÉSACTIVÉE (pas de carte ou option --sans-securite)")

    def zone_interdite(p):
        if navigation is None:
            return False
        c = pl.monde_vers_case(p, origine_nav)
        if not all(0 <= c[i] < navigation.shape[i] for i in range(3)):
            return False
        return bool(navigation[c])

    client = airsim.MultirotorClient()
    client.confirmConnection()
    try:                                                                # la caméra "suivi" existe-t-elle ?
        client.simGetImages([airsim.ImageRequest(NOM_CAMERA, airsim.ImageType.Scene, False, False)])
    except Exception as erreur:
        raise SystemExit(f"Caméra '{NOM_CAMERA}' introuvable ({erreur}). Ajoute-la dans settings.json "
                         f"(voir les instructions) puis relance CityEnviron.")
    client.enableApiControl(True)
    client.armDisarm(True)

    if args.depart_drone is not None:
        # Téléportation (sans vol) à 5 m au-dessus du niveau du point de départ, cap vers la cible
        cap0 = math.atan2(args.cible_approx[1] - args.depart_drone[1], args.cible_approx[0] - args.depart_drone[0])
        client.simSetVehiclePose(airsim.Pose(airsim.Vector3r(float(args.depart_drone[0]), float(args.depart_drone[1]), -5.0),
                                             airsim.to_quaternion(0.0, 0.0, cap0)), True)
        time.sleep(1.5)
        print(f"Drone téléporté en Nord {args.depart_drone[0]:.0f}, Est {args.depart_drone[1]:.0f}")
    depart = client.simGetVehiclePose().position
    if args.depart_drone is None and math.hypot(depart.x_val, depart.y_val) > 3.0:
        print(f"ATTENTION : le drone n'est pas au point de départ (Nord {depart.x_val:.1f}, Est {depart.y_val:.1f}). "
              f"Pour des essais comparables, remets-le au départ (touche R dans le simulateur, ou relance-le).")
    controleur = ControleurSuivi(args.hauteur, args.distance, args.vitesse_max, args.cible_approx)
    journal = []
    signe_lacet = 1.0
    # Écriture des images dans un fil séparé : le disque ne ralentit plus la boucle de contrôle
    file_images = queue.Queue()

    def ecrire_images():
        while True:
            element = file_images.get()
            if element is None:
                return
            try:
                cv2.imwrite(element[0], element[1], [cv2.IMWRITE_JPEG_QUALITY, 70])
            except Exception:
                pass

    fil_images = threading.Thread(target=ecrire_images, daemon=True)
    fil_images.start()
    try:
        client.takeoffAsync().join()
        client.moveToZAsync(-args.hauteur, 2).join()
        p_dec = client.simGetVehiclePose().position
        cap = math.degrees(math.atan2(args.cible_approx[1] - p_dec.y_val, args.cible_approx[0] - p_dec.x_val))
        client.rotateToYawAsync(cap).join()
        client.hoverAsync().join()
        time.sleep(1.0)
        signe_lacet = calibrer_lacet(client, airsim)

        couleur, profondeur, _ = lire_images(client, airsim, args.profondeur_front)
        K = pc.matrice_intrinseque(couleur.shape[1], couleur.shape[0])
        cv2.imwrite("suivi_apercu.png", couleur)                        # aperçu : pour vérifier l'inclinaison de la caméra
        modele(couleur, device=appareil, verbose=False)                 # échauffement
        print(f"\nEn attente de la cible vers Nord {args.cible_approx[0]:.0f}, Est {args.cible_approx[1]:.0f} "
              f"(appuie sur Entrée dans le terminal de cible_scriptee.py)...")

        debut_global = time.time()
        verite_live = None                                              # vérité terrain relue pendant le vol (diagnostic)
        debut_suivi = None
        dernier_affichage = 0.0
        dernier_diag_acq, n_diag_acq = 0.0, 0
        dernier_msg_obstacle = 0.0
        reference_collision = client.simGetCollisionInfo().time_stamp
        collisions = 0
        arret = "durée écoulée"
        capteur, numero_image = None, 0
        if not args.sequentiel:
            capteur = Capteur(airsim, args.profondeur_front)
            capteur.start()
            print("Lecture des images : fil caméra séparé (option --sequentiel pour l'ancien mode)")
        t_dernier_ordre = None
        while True:
            t_boucle = time.time()                                      # début du cycle (attente de l'image comprise)
            if capteur is not None:
                numero_image, mesure = capteur.prendre(numero_image)
                couleur, profondeur, profondeur_front, pos, R, rot_cam, t0, t_image = mesure
            else:
                t0 = time.time()
                couleur, profondeur, profondeur_front = lire_images(client, airsim, args.profondeur_front)
                t_image = time.time()
                pose = client.simGetVehiclePose()
                p, q = pose.position, pose.orientation
                pos = np.array([p.x_val, p.y_val, p.z_val])
                R = pc.rotation_depuis_quaternion(q.w_val, q.x_val, q.y_val, q.z_val)
                rot_cam = lire_rotation_camera(client, airsim, R)
            t_ms_image = 1000 * (t_image - t0)

            # --- Détection YOLO : position 3D, classe et apparence de chaque véhicule ---
            t_avant_yolo = time.time()
            t_milieu = (t0 + t_image) / 2
            resultat = modele(couleur, device=appareil, verbose=False, conf=SEUIL_CONFIANCE_CIBLE, classes=CLASSES_COCO)[0]
            detections, boites_sans_profondeur = extraire_detections(resultat, couleur, profondeur, K, pos, R, rot_cam,
                                                                     controleur, t_milieu)
            t_apres_yolo = time.time()

            # --- Contrôle ---
            ordre = controleur.etape(t_milieu, pos, R, detections)
            t_apres_controle = time.time()
            if controleur.dernier_relais is not None:
                ancien, nouveau, ecart_app = controleur.dernier_relais
                controleur.dernier_relais = None
                print(f"  RELAIS : la cible passe de la piste #{ancien} à la piste #{nouveau} (écart d'apparence {ecart_app:.2f})")
            # Diagnostic de l'acquisition : une image toutes les 3 s (même si la cible n'est jamais acquise)
            if controleur.etat == "ACQUISITION" and not args.sans_images and t0 - dernier_diag_acq > 3.0 and n_diag_acq < 40:
                dernier_diag_acq, n_diag_acq = t0, n_diag_acq + 1
                image = couleur.copy()
                for d in detections:
                    x1, y1, x2, y2 = [int(c) for c in d["boite"]]
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                for b in boites_sans_profondeur:
                    cv2.rectangle(image, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 165, 255), 1)
                cv2.putText(image, f"ACQ t={t0 - debut_global:5.1f}s det={len(detections)} brutes={len(resultat.boxes)} "
                                   f"pistes={len(controleur.banque.pistes)} drone N{pos[0]:.0f} E{pos[1]:.0f} "
                                   f"cap {math.degrees(math.atan2(R[1, 0], R[0, 0])):.0f}",
                            (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                os.makedirs(dossier_images, exist_ok=True)
                file_images.put((os.path.join(dossier_images, f"acq_{n_diag_acq:02d}.jpg"), image))
            vitesse = ordre["vitesse"].copy()
            d_obstacle = 30.0
            if not args.sans_evitement:
                vitesse, d_obstacle = sec.ajuster_vitesse(profondeur_front, R, vitesse, sec.lire_lidar(client))
                if d_obstacle < 12.0 and t0 - dernier_msg_obstacle > 2.0:
                    dernier_msg_obstacle = t0
                    print(f"  OBSTACLE à {d_obstacle:.1f} m devant : vitesse limitée à {np.linalg.norm(vitesse[:2]):.1f} m/s")

            # Sécurité : on ne va pas là où la carte dit "interdit" dans les 3 prochaines secondes
            bloque = any(zone_interdite(pos + vitesse * h) for h in (1.0, 2.0, 3.0))
            if bloque:
                vitesse[:2] = 0.0
            # L'ordre doit durer plus longtemps qu'un cycle, sinon le drone s'arrête entre deux ordres (à-coups).
            maintenant = time.time()
            periode = DUREE_COMMANDE if t_dernier_ordre is None else maintenant - t_dernier_ordre
            t_dernier_ordre = maintenant
            duree_ordre = float(np.clip(1.5 * periode, DUREE_COMMANDE, 1.5))
            client.moveByVelocityAsync(float(vitesse[0]), float(vitesse[1]), float(vitesse[2]), duree_ordre,
                                       yaw_mode=airsim.YawMode(True, float(signe_lacet * ordre["taux_lacet_deg"])))

            info = client.simGetCollisionInfo()
            collision = bool(info.has_collided and info.time_stamp != reference_collision)
            if collision:
                collisions += 1
                reference_collision = info.time_stamp
                ip = info.impact_point
                print(f"  COLLISION avec « {info.object_name} » en Nord {ip.x_val:.1f}, Est {ip.y_val:.1f}, "
                      f"hauteur {-ip.z_val:.1f} m (drone en Nord {pos[0]:.1f}, Est {pos[1]:.1f}, "
                      f"hauteur {-pos[2]:.1f} m ; distance mesurée devant : {d_obstacle:.1f} m)")

            if controleur.etat != "ACQUISITION" and debut_suivi is None:
                debut_suivi = t0
                print("Cible acquise : suivi en cours.")
            if controleur.etat != "ACQUISITION":
                # --- Diagnostic : où est vraiment la cible, et que voit la caméra ? ---
                # La vérité terrain est relue à chaque cycle tant que cible_scriptee.py est en train de l'écrire
                if verite_live is None or verite_live[-1, 0] + 0.1 < t_milieu < verite_live[-1, 0] + 3.0:
                    nouvelle = lire_verite_vivante(FICHIER_VERITE, debut_global)
                    if nouvelle is not None:
                        verite_live = nouvelle
                verite_vivante = verite_live
                vrai = None
                if verite_vivante is not None and verite_vivante[0, 0] <= t_milieu <= verite_vivante[-1, 0] + 0.5:
                    vrai = (float(np.interp(t_milieu, verite_vivante[:, 0], verite_vivante[:, 1])),
                            float(np.interp(t_milieu, verite_vivante[:, 0], verite_vivante[:, 2])))
                pixel_vrai = None
                if not args.sans_images:
                    image = couleur.copy()
                    for d in detections:                                           # vert : détections YOLO utilisables
                        x1, y1, x2, y2 = [int(c) for c in d["boite"]]
                        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(image, f"{d['conf']:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.45, (0, 255, 0), 1, cv2.LINE_AA)
                    for b in boites_sans_profondeur:                               # orange : détectée mais sans distance
                        cv2.rectangle(image, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 165, 255), 1)
                    if ordre["cible"] is not None:                                 # rouge : où le filtre pense qu'elle est
                        marqueur(cv2, image, ordre["cible"], K, pos, R, (0, 0, 255), "estimee", 1.7, rot_cam)
                    if vrai is not None:                                           # cyan : où elle est vraiment
                        pixel_vrai = marqueur(cv2, image, vrai, K, pos, R, (255, 255, 0), "VRAIE", 1.7, rot_cam)
                    cv2.putText(image, f"t={t_milieu - debut_global:5.1f}s {ordre['etat']} "
                                       f"{'vue' if ordre['visible'] else 'cachee'} det={len(detections)}",
                                (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                    os.makedirs(dossier_images, exist_ok=True)
                    file_images.put((os.path.join(dossier_images, f"{len(journal):03d}.jpg"), image))
                elif vrai is not None:
                    p_px = pc.monde_vers_pixel(np.array([vrai[0], vrai[1], 1.7 - HAUTEUR_CENTRE_VOITURE]), K, pos, R, INCLINAISON, rot_cam)
                    pixel_vrai = None if p_px is None else (p_px[0], p_px[1])
                journal.append({"t": t_milieu, "pos": pos.copy(), "R": R.copy(), "rot_cam": rot_cam, "etat": ordre["etat"],
                                "visible": ordre["visible"], "commande": vitesse.copy(),
                                "cible_estimee": None if ordre["cible"] is None else ordre["cible"].copy(),
                                "collision": collision, "sol_z": 1.7, "d_obstacle": d_obstacle,
                                "lacet_deg": math.degrees(math.atan2(R[1, 0], R[0, 0])),
                                "n_det": len(detections), "id_piste": controleur.cible_id,
                                "n_pistes": len(controleur.banque.pistes),
                                "tangage_deg": math.degrees(-math.asin(float(np.clip(R[2, 0], -1.0, 1.0)))),
                                "roulis_deg": math.degrees(math.atan2(R[2, 1], R[2, 2])),
                                "v_est": None if ordre["vitesse_cible"] is None else np.array(ordre["vitesse_cible"]).copy(),
                                "vrai": vrai, "pixel_vrai": pixel_vrai,
                                "ms_image": t_ms_image, "ms_yolo": 1000 * (t_apres_yolo - t_avant_yolo),
                                "ms_controle": 1000 * (t_apres_controle - t_apres_yolo),
                                "ms_diag": 1000 * (time.time() - t_apres_controle),
                                "ms_cycle": 1000 * (time.time() - t_boucle)})

            if t0 - dernier_affichage >= 1.0:
                dernier_affichage = t0
                if ordre["cible"] is not None:
                    print(f"  {ordre['etat']:<10} {'vue ' if ordre['visible'] else 'cachée'} | cible Nord {ordre['cible'][0]:6.1f}, "
                          f"Est {ordre['cible'][1]:6.1f} | distance {ordre['distance']:5.1f} m | "
                          f"drone {np.linalg.norm(vitesse[:2]):.1f} m/s{' | ARRÊT SÉCURITÉ' if bloque else ''}"
                          f" | cycle {1000 * (time.time() - t_boucle):.0f} ms")
                else:
                    print(f"  ACQUISITION : aucune cible dans les {RAYON_ACQUISITION:.0f} m de la position indiquée")

            if collision:
                arret = "collision"
                break
            if controleur.etat == "ABANDON":
                arret = "cible perdue trop longtemps"
                break
            if debut_suivi is not None and t0 - debut_suivi > args.duree:
                break
            if debut_suivi is None and t0 - debut_global > args.attente:
                arret = "cible jamais vue"
                break

        print(f"\nFin du suivi : {arret}")
        client.hoverAsync().join()
    except KeyboardInterrupt:
        print("\nInterrompu par l'utilisateur.")
    finally:
        # Bilan et atterrissage prudent
        try:
            capteur.arret.set()
        except Exception:
            pass
        file_images.put(None)
        fil_images.join(timeout=30)
        try:
            verite = np.loadtxt(FICHIER_VERITE, delimiter=",", skiprows=1, ndmin=2) if os.path.exists(FICHIER_VERITE) else None
            if verite is not None:
                verite = verite[:, [0, 1, 2]]
            if journal:
                with open("suivi_journal.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    # Les 11 premières colonnes sont inchangées ; les suivantes servent au diagnostic
                    w.writerow(["temps", "etat", "visible", "drone_nord", "drone_est", "drone_z", "cible_nord", "cible_est",
                                "cmd_nord", "cmd_est", "cmd_bas", "lacet_deg", "n_detections", "id_piste", "n_pistes",
                                "vit_est_nord", "vit_est_est", "vraie_nord", "vraie_est", "vraie_u", "vraie_v",
                                "tangage_deg", "roulis_deg", "collision",
                                "ms_image", "ms_yolo", "ms_controle", "ms_diag", "ms_cycle",
                                "cam_lacet_deg", "cam_tangage_deg", "cam_roulis_deg", "d_obstacle_m"])
                    nan = float("nan")
                    for j in journal:
                        ce = j["cible_estimee"] if j["cible_estimee"] is not None else (nan, nan)
                        ve = j["v_est"] if j["v_est"] is not None else (nan, nan)
                        vr = j["vrai"] if j["vrai"] is not None else (nan, nan)
                        px = j["pixel_vrai"] if j["pixel_vrai"] is not None else (nan, nan)
                        w.writerow([f"{j['t']:.3f}", j["etat"], int(j["visible"]), *[f"{x:.2f}" for x in j["pos"]],
                                    f"{ce[0]:.2f}", f"{ce[1]:.2f}", *[f"{x:.2f}" for x in j["commande"]],
                                    f"{j['lacet_deg']:.1f}", j["n_det"], j["id_piste"], j["n_pistes"],
                                    f"{ve[0]:.2f}", f"{ve[1]:.2f}", f"{vr[0]:.2f}", f"{vr[1]:.2f}",
                                    f"{px[0]:.0f}", f"{px[1]:.0f}",
                                    f"{j['tangage_deg']:.1f}", f"{j['roulis_deg']:.1f}", int(j["collision"]),
                                    f"{j['ms_image']:.0f}", f"{j['ms_yolo']:.0f}", f"{j['ms_controle']:.0f}",
                                    f"{j['ms_diag']:.0f}", f"{j['ms_cycle']:.0f}",
                                    *(["nan"] * 3 if j["rot_cam"] is None else
                                      [f"{a:.1f}" for a in angles(j["R"] @ j["rot_cam"])]),
                                    f"{j['d_obstacle']:.1f}"])
                shutil.copy2("suivi_journal.csv", os.path.join(dossier_vol, "suivi_journal.csv"))
                calculer_bilan(journal, verite, pc.matrice_intrinseque(640, 480))
            # La vérité terrain de CE vol (seulement si elle a été écrite pendant ce vol, pas un ancien fichier)
            if os.path.exists(FICHIER_VERITE) and os.path.getmtime(FICHIER_VERITE) >= t_lancement:
                shutil.copy2(FICHIER_VERITE, os.path.join(dossier_vol, "cible_verite.csv"))
            else:
                print("Pas de vérité terrain écrite pendant ce vol : elle n'est pas archivée.")
            print(f"\nVol archivé dans : {dossier_vol}")
        except Exception as erreur:
            print("Bilan impossible :", erreur)
        from planificateur import atterrir_proprement
        if atterrir_proprement(client, airsim):
            client.armDisarm(False)
            client.enableApiControl(False)


if __name__ == "__main__":
    main()
