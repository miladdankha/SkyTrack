# ============================================================
# pilote_interactif.py : pilotage du drone avec retour caméra EN DIRECT et choix de la cible à la souris.
#
# Une fenêtre affiche l'image de la caméra « suivi » avec les véhicules détectés par YOLO (boîte + numéro de piste #n
# stable d'une image à l'autre). Trois boutons (et des raccourcis clavier) :
#       DECOLLER (T)        ATTERRIR (L)        ARRETER LE SUIVI (Espace)        QUITTER (Echap)
# Un clic sur la boîte d'un véhicule en fait la cible : le drone la suit (Kalman + PID de suivi_cible.py : 20 m, 12 m de
# haut) jusqu'à ARRETER LE SUIVI (il reste alors en vol stationnaire, il ne se pose pas).
#
# Deux fils :
#   - fil PRINCIPAL = interface (OpenCV) : redessinée ~60 fois par seconde, réactive aux clics même si la caméra n'envoie
#     que ~4 images par seconde. Il ne touche JAMAIS à AirSim ;
#   - fil PILOTE = seul à parler à AirSim (un seul client) : images, YOLO, pistes de Kalman, ordres de vol.
# Les ordres de l'interface (décoller, choisir #n...) passent par une file ; l'image annotée passe en sens inverse.
#
# Différence avec suivi_cible.py : la cible est choisie PAR TOI. Il n'y a ni acquisition automatique ni relais vers un
# autre véhicule. Si la cible est perdue (6 s sans mesure), le drone se met en vol stationnaire ; la piste reste mémorisée
# 20 s (elle reprend seule si CE véhicule réapparaît là où il est attendu), puis elle est relâchée : reclique alors.
#
# Sécurités conservées : arrêt devant les zones interdites de carte_voxels.npy, ralentissement devant un obstacle (LiDAR),
# aucun moteur coupé en l'air, atterrissage sûr (planificateur.atterrir_proprement) si on ferme la fenêtre, Echap ou Ctrl+C.
#
# Utilisation (CityEnviron lancé), depuis C:\SkyTrack :
#   python pilote_interactif.py
#   python pilote_interactif.py --depart-drone 14 100          (téléporte le drone sur l'avenue, cap Est)
# Le drone ne décolle PAS tout seul : appuie sur DECOLLER (T).
# ============================================================

import argparse
import csv
import datetime
import math
import os
import queue
import sys
import threading
import time
import traceback
import unicodedata
from collections import deque

import cv2
import numpy as np

import perception as pc
import suivi_cible as sc
sc.PORTE_REPRISE_BASE, sc.PORTE_REPRISE_PAR_S = 5.0, 1.0      # pilote : reprise de la cible cachée dans une zone plus petite
import securite_profondeur as sec

FENETRE = "Sky Track - pilote interactif"
HAUTEUR_BANDEAU = 62
HAUTEUR_BOUTONS = 96
T_PERDUE_RELACHE = 20.0               # une cible perdue est relâchée après 20 s sans mesure (s)
NOM_VOITURE_SCRIPTEE = "cible_sky_track"   # la voiture créée par cible_scriptee.py (pour afficher la distance réelle)
ROUGE, VERT, ORANGE, JAUNE = (0, 0, 255), (0, 200, 0), (0, 165, 255), (0, 255, 255)
BLANC, GRIS, NOIR, CYAN = (255, 255, 255), (130, 130, 130), (0, 0, 0), (255, 255, 0)


def sans_accents(texte):
    """Les polices d'OpenCV n'affichent pas les accents."""
    return unicodedata.normalize("NFKD", texte).encode("ascii", "ignore").decode()


def log(texte):
    print(f"[pilote] {texte}", flush=True)


# ------------------------------------------------------------
# Échanges entre l'interface et le pilote
# ------------------------------------------------------------
class Instantane:
    """Ce que l'interface affiche : l'image d'un cycle du pilote et tout ce qui l'accompagne."""

    def __init__(self, **champs):
        self.image = None            # image BGR de la caméra (480 x 640)
        self.boites = []             # [{"box": (x1,y1,x2,y2), "pid": n ou None, "conf": f, "cible": bool}]
        self.predite = None          # {"u": f, "v": f, "dedans": bool} : position prédite de la cible (pixels de l'image)
        self.phase = "AU_SOL"        # AU_SOL, DECOLLAGE, STATIONNAIRE, SUIVI, OCCLUSION, PERDUE, ATTERRISSAGE
        self.cible_id = None
        self.hauteur = 0.0
        self.distance = None         # distance estimée à la cible (m)
        self.distance_reelle = None  # distance réelle à la voiture scriptée si c'est la cible (m)
        self.vitesse = 0.0
        self.fps = 0.0
        self.figee = None            # texte d'un bandeau « opération en cours » (atterrissage...)
        self.numero = 0              # numéro du cycle
        self.__dict__.update(champs)


class Partage:
    def __init__(self):
        self.verrou = threading.Lock()
        self.instantane = None
        self.commandes = queue.Queue()
        self.message = ("", 0.0)
        self.erreur = None
        self.fini = threading.Event()
        self.arret = threading.Event()

    def publier(self, instantane):
        with self.verrou:
            self.instantane = instantane

    def lire(self):
        with self.verrou:
            return self.instantane

    def dire(self, texte):
        self.message = (texte, time.time())
        log(texte)


# ------------------------------------------------------------
# Pistes et contrôleur : la cible est choisie à la main
# ------------------------------------------------------------
SEUIL_APPARENCE = 0.55          # distance d'apparence (0 = identique, 1 = opposé) au-delà de laquelle une détection n'est PAS la cible
VITESSE_PIETON_MAX = 3.5        # un piéton ne dépasse pas ce qu'il peut courir (m/s) : au-delà, la vitesse estimée est fausse
RAYON_REPRISE_PIETON = (3.0, 2.0, 12.0)   # (rayon de départ m, m par seconde de disparition, plafond m) autour de la prévision
SIGMA_ACC_VEHICULE = 4.5       # voiture : accélérations fortes (0 -> 14 m/s en ~3 s pour le trafic de la ville)
RATTRAPAGE = 0.5                # m/s de vitesse en plus par mètre de retard au-delà de distance + 5 m
SIGMA_ACC_PIETON = 0.8          # un piéton accélère peu : filtre de Kalman plus raide (vitesse moins bruitée) que pour une voiture (2,5)
N_REFERENCE = 10                # images utilisées pour l'empreinte de référence de la cible
SEUIL_REFERENCE = 0.50          # écart maximal à cette référence pour reprendre la cible
ABSENCE_REPRISE_MAX = 5.0       # s : après 5 s sans la voir, pas de reprise automatique (PERDUE)
ABSENCE_REPRISE_SOUPLE = 3.0    # s : au-delà, reprise seulement si la couleur est quasi identique
D_MONTEE = 10.0                 # m : obstacle (branches) à moins de ça devant, à hauteur du drone -> il monte
PALIER_MONTEE = 3.0             # m : devant un feuillage, on vise 3 m au-dessus de la hauteur réellement atteinte
V_MONTEE, V_REDESCENTE = 4.0, 1.5   # m/s : montée devant un obstacle ; redescente vers la hauteur de vol quand c'est libre
BONUS_MAX = 12.0                # m : on monte au plus de ça au-dessus de la hauteur de vol
HAUTEUR_TRANSIT = 28.0          # m : hauteur du trajet de RETOUR AU DEPART (au-dessus des arbres du quartier)
RAYON_CIBLE_BASE, RAYON_CIBLE_PAR_S = 4.0, 2.0   # m, m/s : la cible ne peut pas « sauter » plus loin que ça de sa prévision
LATERAL_BASE, LATERAL_PAR_S, LATERAL_MAX = 2.5, 0.3, 3.5          # m, m/s : ni se décaler de côté (perpendiculairement à sa route) de plus que ça
RECUL_BASE, RECUL_PAR_S = 2.0, 1.0               # m, m/s : ni reculer (la voiture qui suit, souvent du même modèle)
RAYON_GAREE_VIVANTE = 2.0                        # m : une détection sur une voiture ARRÊTÉE déjà suivie n'est pas la cible qui roule
RAYON_REPRISE_MAX = 8.0         # m : une cible ne peut pas être reprise plus loin que ça de sa position prévue
SEUIL_IDENTIQUE = 0.35          # couleur quasi identique : seule condition pour reprendre une piste plus ancienne
COEXISTENCE_MAX = 3             # une piste vue plus de 3 fois en même temps que la cible est un AUTRE objet
SEUIL_DOUBLON = 0.45            # tout près de la cible prévue (RAYON_DOUBLON), on tolère plus d'écart de couleur
RAYON_DOUBLON = 4.0             # m
DECROISSANCE_VITESSE = 6.0      # s : cible non vue depuis plus de 2,5 s -> sa vitesse estimée diminue (une voiture qui s'arrête ne « file » pas)
DEBUT_DECROISSANCE = 2.5        # s : avant, on garde la vitesse (une voiture cachée par un arbre continue de rouler)
GAIN_ARRIERE = 0.5              # 1/s : poursuite par l'arrière (le drone se place DERRIÈRE la voiture, dans l'axe de sa route)
VITESSE_ARRIERE_MIN = 2.5       # m/s : en dessous, la direction de la voiture n'est pas sûre : on garde l'ancien placement
PROBATION_IMMOBILE = 12.0       # s : v14. Cible qui ROULAIT, retrouvée après > 1 s d'absence, puis immobile plus longtemps que le plus
                                # long arrêt du trafic (11,8 s en 2400 s simulées) : c'était un objet fixe (voiture garée). On la lâche.
RAYON_FAUX_FIXE = 3.0           # m : ensuite, plus aucune détection acceptée à moins de 3 m de cet objet fixe (tant que la cible roulait)
D_ANTICIPATION = 25.0           # m : v14 --montee-anticipee : on regarde les feuillages jusqu'à 25 m devant (au lieu de 10)
COULOIR_ANTICIPATION = 3.0      # m : de part et d'autre de la route du drone
MARGE_CIME = 2.0                # m : on vise 2 m au-dessus de la plus haute branche vue dans ce couloir
SEUIL_FEUILLAGE = 3.0           # m : pixel de profondeur plus proche que ça = la caméra est dans (ou contre) un feuillage
SEUIL_REID = 0.50               # plus strict : pour reconnaître la cible sous une nouvelle piste après une disparition


def signature_apparence(image, boite):
    """« Empreinte » de couleur d'un véhicule : histogramme HSV du centre de sa boîte (BGR en entrée)."""
    x1, y1, x2, y2 = boite
    h_i, w_i = image.shape[:2]
    w, h = x2 - x1, y2 - y1
    xa, xb = int(max(0, x1 + 0.2 * w)), int(min(w_i, x2 - 0.2 * w))
    ya, yb = int(max(0, y1 + 0.2 * h)), int(min(h_i, y2 - 0.2 * h))
    if xb - xa < 3 or yb - ya < 3:
        return None
    hsv = cv2.cvtColor(image[ya:yb, xa:xb], cv2.COLOR_BGR2HSV)
    # teinte x saturation SANS la luminosité : une ombre de bâtiment assombrit la voiture mais ne change pas sa couleur.
    # Les pixels presque noirs (teinte sans signification) sont ignorés.
    masque = (hsv[:, :, 2] >= 35).astype(np.uint8)
    if int(masque.sum()) < 5:
        masque = None
    hist = cv2.calcHist([hsv], [0, 1], masque, [12, 4], [0, 180, 0, 256]).astype(np.float32)
    hist = 0.25 * np.roll(hist, 1, axis=0) + 0.5 * hist + 0.25 * np.roll(hist, -1, axis=0)     # teinte : circulaire
    p = np.concatenate((hist[:, :1], hist, hist[:, -1:]), axis=1)
    hist = (0.25 * p[:, 0:4] + 0.5 * hist + 0.25 * p[:, 2:6]).flatten().astype(np.float32)
    total = float(hist.sum())
    return None if total <= 0 else hist / total


def distance_apparence(a, b):
    """Distance de Bhattacharyya entre deux empreintes (0 = même couleur). Inconnu -> 0 : pas de veto sans information."""
    if a is None or b is None:
        return 0.0
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


class Capteur(threading.Thread):
    """Lit en continu images + pose avec SA PROPRE connexion AirSim. La lecture d'une image prend ~130 ms (le simulateur
    doit la dessiner) : pendant que le pilote analyse l'image n, l'image n+1 est déjà en cours de lecture."""

    def __init__(self, airsim, avec_front, alterner=False):
        super().__init__(name="capteur", daemon=True)
        self.airsim, self.avec_front = airsim, avec_front
        self.alterner, self.profondeur_memo = alterner, None     # alterner : profondeur une image sur deux (couleur seule ~3 fois plus rapide)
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
                if self.alterner and self.profondeur_memo is not None and self.numero % 2 == 1:
                    rep = client.simGetImages([self.airsim.ImageRequest(sc.NOM_CAMERA, self.airsim.ImageType.Scene, False, False)])[0]
                    couleur = np.frombuffer(rep.image_data_uint8, dtype=np.uint8).reshape(rep.height, rep.width, 3).copy()
                    profondeur, front = self.profondeur_memo, getattr(self, "front_memo", None)   # profondeurs de l'image précédente
                else:
                    couleur, profondeur, front = sc.lire_images(client, self.airsim, self.avec_front)
                    self.profondeur_memo, self.front_memo = profondeur, front
                t_image = time.time()
                pose = client.simGetVehiclePose()
                q, p = pose.orientation, pose.position
                pos = np.array([p.x_val, p.y_val, p.z_val])
                R = pc.rotation_depuis_quaternion(q.w_val, q.x_val, q.y_val, q.z_val)
                rot_cam = sc.lire_rotation_camera(client, self.airsim, R)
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


def iou_boites(a, b):
    """Recouvrement (intersection / union) de deux boîtes [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


class BanqueIdentifiee(sc.BanquePistes):
    """BanquePistes qui dit, pour chaque détection, de quelle piste (#n) il s'agit, y compris pour une piste créée à
    l'instant (ce que BanquePistes ne renvoie pas)."""

    def __init__(self, seuil_app=SEUIL_APPARENCE, reidentification=True):
        super().__init__()
        self.det_vers_piste = {}
        self.seuil_app = seuil_app
        self.conf_normale = 0.0                  # confiance en dessous de laquelle une détection ne met pas à jour la taille de la piste
        self.reidentification = reidentification
        self.dist_app_cible = float("nan")       # apparence : écart entre la cible et la détection qui lui est attribuée
        self.evenement_reid = None
        self.n_reid = 0
        self.n_refus_distance = 0                # détections refusées à la cible car trop loin de sa prévision
        self.n_sauts = 0                         # mises à jour « brusques » de la cible grâce au suiveur d'image
        self.faux_fixes = []                     # v14 : objets fixes pris à tort pour la cible (voitures garées)
        self.n_faux = 0
        self.probation = None                    # (t, position) : cible retrouvée, on vérifie qu'elle roule encore
        self._v_vue, self._vu_prec = 0.0, None   # vitesse de la cible quand elle était vue ; dernier instant où elle l'était

    # La cible n'accepte QUE une détection d'apparence compatible : une autre voiture ne peut plus la « voler ».
    def _compatible(self, piste, detection, absence):
        """Une personne reste une personne, un véhicule un véhicule ; et la taille à l'image ne peut pas changer de plus
        d'un facteur 2,5 (4 après quelques secondes sans mesure) : un bâtiment, un camion ou un autre gabarit n'est pas la cible."""
        pers = getattr(piste, "personne", None)
        if pers is not None and detection.get("personne") is not None and bool(detection["personne"]) != bool(pers):
            return False
        ta, tb = getattr(piste, "taille_px", None), detection.get("taille_px")
        if ta and tb:
            lim = 2.5 if absence <= 4.0 else 4.0
            if not (1.0 / lim <= tb / ta <= lim):
                return False
        return True

    def _admissible(self, piste, detection, t, protegee):
        if piste.id != protegee:
            return True
        absence = t - piste.dernier_vu
        if not self._compatible(piste, detection, absence):
            return False
        if not self._pres_de_la_prevision(piste, detection, t):
            return False                                       # une voiture ne se déplace pas de côté de 10 m en 1 s
        if getattr(piste, "personne", False):                          # un piéton se déplace de quelques mètres par seconde au plus
            r0, r1, rmax = RAYON_REPRISE_PIETON
            if float(np.linalg.norm(detection["pos"][:2] - piste.kf.position)) > min(r0 + r1 * absence, rmax):
                return False
        if distance_apparence(getattr(piste, "sig_ref", None), detection.get("sig")) > SEUIL_REFERENCE + 0.1:
            return False                                       # trop loin de l'apparence de la cible au moment du choix
        return distance_apparence(getattr(piste, "sig", None), detection.get("sig")) <= self.seuil_app

    def _pres_de_la_prevision(self, piste, detection, t):
        """Vrai si la détection peut être la cible : à moins de min(4 + 2 x absence, 8) m de sa prévision, pas décalée de côté
        par rapport à sa route, et pas posée sur une voiture arrêtée déjà suivie (quand la cible roule)."""
        if getattr(piste, "personne", False):
            return True                                        # piétons : règles RAYON_REPRISE_PIETON
        absence = max(0.0, t - piste.dernier_vu)
        if self._v_vue > 2.0 and any(float(np.linalg.norm(detection["pos"][:2] - f)) < RAYON_FAUX_FIXE for f in self.faux_fixes):
            self.n_refus_distance += 1                         # v14 : objet fixe déjà pris à tort pour la cible qui roulait
            return False
        dt = (t - piste.kf.t) if piste.kf.t is not None else 0.0
        prevue = piste.kf.position + piste.kf.vitesse * max(0.0, dt)
        ecart_vec = detection["pos"][:2] - prevue
        ecart = float(np.linalg.norm(ecart_vec))
        if ecart > min(RAYON_CIBLE_BASE + RAYON_CIBLE_PAR_S * absence, RAYON_REPRISE_MAX):
            self.n_refus_distance += 1
            return False
        v = piste.fiable[2] if getattr(piste, "fiable", None) is not None else piste.kf.vitesse
        vn = float(np.linalg.norm(v))
        if vn > 2.0:                                           # la cible roule
            u = v / vn
            lateral = abs(float(ecart_vec[0] * u[1] - ecart_vec[1] * u[0]))
            if lateral > min(LATERAL_BASE + LATERAL_PAR_S * absence, LATERAL_MAX):
                self.n_refus_distance += 1                     # une voiture ne glisse pas de côté
                return False
            if float(np.dot(ecart_vec, u)) < -(RECUL_BASE + RECUL_PAR_S * absence):
                self.n_refus_distance += 1                     # ni ne recule d'un coup : c'est la voiture qui la suit
                return False
            if ecart > 1.5:
                for q in self.pistes.values():                 # voiture garée suivie en ce moment, juste là : c'est elle, pas la cible
                    if q is piste or q.n_obs < 3 or t - q.dernier_vu > 1.5 or getattr(q, "personne", False):
                        continue
                    if float(np.linalg.norm(q.kf.vitesse)) < 1.0 and float(np.linalg.norm(detection["pos"][:2] - q.kf.position)) < RAYON_GAREE_VIVANTE:
                        self.n_refus_distance += 1
                        return False
        return True

    def _detection_du_suiveur(self, t, detections, protegee):
        """Indice de la détection qui porte le numéro (suiveur d'image) de la cible, si elle est plausible ; sinon None."""
        p = self.pistes.get(protegee) if protegee is not None else None
        tid = getattr(p, "tid", None) if p is not None else None
        if tid is None:
            return None
        for j, d in enumerate(detections):
            if d.get("tid") == tid:
                if not self._pres_de_la_prevision(p, d, t):
                    return None                                # le suiveur d'image a donné le numéro à une autre voiture
                da = distance_apparence(getattr(p, "sig", None), d.get("sig"))
                if (self._compatible(p, d, t - p.dernier_vu) and da <= SEUIL_DOUBLON
                        and distance_apparence(getattr(p, "sig_ref", None), d.get("sig")) <= SEUIL_REFERENCE):
                    return j
                return None
        return None

    def _forcer(self, t, pos_drone, pid, d):
        """Mise à jour de la cible avec SA détection, même si elle est loin de la prévision (la voiture a démarré,
        freiné ou tourné d'un coup) : au-delà de la porte statistique, on repart de la mesure (vitesse rendue incertaine)."""
        p = self.pistes[pid]
        mesure = d["pos"][:2]
        sigma = sc.sigma_mesure(float(np.linalg.norm(mesure - pos_drone[:2])))
        m = p.kf.mahalanobis2(mesure, sigma)
        if m > sc.SEUIL_MAHALANOBIS:
            p.kf.x[:2] = mesure
            p.kf.P[:2, :2] = np.eye(2) * sigma ** 2
            p.kf.P[:2, 2:] = 0.0
            p.kf.P[2:, :2] = 0.0
            p.kf.P[2:, 2:] = np.eye(2) * max(3.0 ** 2, float(p.kf.P[2, 2]))
            p.kf.t = t
            self.n_sauts += 1
        else:
            p.kf.mettre_a_jour(mesure, sigma)
        p.dernier_vu = t
        p.n_obs += 1
        p.historique.append((t, mesure.copy()))
        del p.historique[:-30]
        if m < 4.0:
            p.fiable = (t, p.kf.position.copy(), p.kf.vitesse.copy())

    def mettre_a_jour(self, t, pos_drone, detections, protegee=None):
        if protegee != getattr(self, "_protegee_prec", None):
            self._protegee_prec = protegee
            if protegee in self.pistes:
                self.pistes[protegee].n_ref = 0
                self.pistes[protegee].sig_ref = None
            self.probation, self._v_vue, self._vu_prec, self.faux_fixes = None, 0.0, None, []
        avant = set(self.pistes)
        j_force = self._detection_du_suiveur(t, detections, protegee)
        if j_force is None:
            affectation = super().mettre_a_jour(t, pos_drone, detections, protegee)
            prises = set(affectation.values())
            libres = [j for j in range(len(detections)) if j not in prises]
        else:
            reste = [k for k in range(len(detections)) if k != j_force]
            aff_r = super().mettre_a_jour(t, pos_drone, [detections[k] for k in reste], protegee)
            affectation = {pid: reste[i] for pid, i in aff_r.items() if pid != protegee}
            libres = [reste[i] for i in range(len(reste)) if i not in set(aff_r.values())]
            self._forcer(t, pos_drone, protegee, detections[j_force])
            affectation[protegee] = j_force
        self.det_vers_piste = {j: pid for pid, j in affectation.items()}
        nouvelles = sorted(pid for pid in self.pistes if pid not in avant)      # créées dans l'ordre des détections libres
        for j, pid in zip(libres, nouvelles):
            self.det_vers_piste[j] = pid
        for j, pid in self.det_vers_piste.items():                           # chaque piste retient le numéro du suiveur d'image
            if pid in self.pistes and detections[j].get("tid") is not None:
                self.pistes[pid].tid = detections[j]["tid"]
        # empreintes de couleur : chaque piste garde la sienne (moyenne glissante)
        self.dist_app_cible = float("nan")
        for j, pid in self.det_vers_piste.items():
            p, sig = self.pistes.get(pid), detections[j].get("sig")
            if p is not None:
                if detections[j].get("personne"):
                    p.kf.sigma_acc = SIGMA_ACC_PIETON
                    p.kf.vitesse_plausible = VITESSE_PIETON_MAX
                elif detections[j].get("personne") is False and getattr(p, "personne", None) is not True:
                    p.kf.sigma_acc = SIGMA_ACC_VEHICULE                    # une voiture de la ville démarre à ~4 m/s² : filtre plus réactif
                if getattr(p, "personne", None) is None and detections[j].get("personne") is not None:
                    p.personne = bool(detections[j]["personne"])
                tp = detections[j].get("taille_px")
                if tp and detections[j].get("conf", 1.0) >= self.conf_normale:
                    p.taille_px = tp if not getattr(p, "taille_px", None) else 0.8 * p.taille_px + 0.2 * tp
            if p is None or sig is None:
                continue
            ancienne = getattr(p, "sig", None)
            if ancienne is None:
                p.sig = sig
                continue
            d = distance_apparence(ancienne, sig)
            if pid == protegee:
                self.dist_app_cible = d
                if getattr(p, "n_ref", 0) < N_REFERENCE and d < 0.45:
                    n = getattr(p, "n_ref", 0)
                    p.sig_ref = sig if n == 0 else (n * p.sig_ref + sig) / (n + 1)
                    p.n_ref = n + 1
            if pid != protegee or d < 0.45:
                p.sig = 0.85 * ancienne + 0.15 * sig
        dt_cycle = t - getattr(self, "_t_prec", t)
        self._t_prec = t
        cible = self.pistes.get(protegee)
        if cible is not None and t - cible.dernier_vu > DEBUT_DECROISSANCE and dt_cycle > 0:
            cible.kf.x[2:] *= float(np.exp(-dt_cycle / DECROISSANCE_VITESSE))
        if protegee in affectation:                             # pistes vues EN MÊME TEMPS que la cible : ce sont d'autres objets
            pc_ = self.pistes[protegee].kf.position
            for pid in affectation:                             # (deux boîtes sur la MÊME voiture, à moins de 4 m, ne comptent pas)
                if pid != protegee and pid in self.pistes and float(np.linalg.norm(self.pistes[pid].kf.position - pc_)) > 4.0:
                    self.pistes[pid].coexiste = getattr(self.pistes[pid], "coexiste", 0) + 1
        self.evenement_reid = None
        if self.reidentification and protegee in self.pistes:
            self._reidentifier(t, protegee, affectation)
        self._verifier_reprise(t, protegee)
        return affectation

    def _verifier_reprise(self, t, protegee):
        """v14 : une cible qui roulait, retrouvée après une disparition, doit rouler de nouveau. Si elle reste immobile plus
        longtemps que le plus long arrêt du trafic, c'est un objet fixe (voiture garée) pris à sa place : on le lâche
        (cible PERDUE, le drone s'arrête) au lieu de le survoler jusqu'à la fin, et on ne le reprendra plus."""
        cible = self.pistes.get(protegee)
        if cible is None or getattr(cible, "personne", False) or cible.dernier_vu != t:
            return
        trou = t - self._vu_prec if self._vu_prec is not None else 0.0
        self._vu_prec = t
        if self.probation is None and trou > 1.0 and self._v_vue > 2.0:
            self.probation = (t, cible.kf.position.copy())
        if self.probation is None:
            self._v_vue = float(np.linalg.norm(cible.kf.vitesse))
            return
        t_p, p0 = self.probation
        if float(np.linalg.norm(cible.kf.position - p0)) > 3.0:
            self.probation = None                               # elle roule : c'était bien elle
        elif t - t_p > PROBATION_IMMOBILE:
            self.faux_fixes.append(p0.copy())
            self.n_faux += 1
            self.probation = None
            cible.dernier_vu = t - max(sc.T_OCCLUSION, ABSENCE_REPRISE_MAX) - 0.1
            cible.kf.x[2:] = 0.0
            log(f"[v14] cible #{protegee} immobile {PROBATION_IMMOBILE:.0f} s depuis sa reprise alors qu'elle roulait à "
                f"{self._v_vue:.1f} m/s : objet fixe en ({p0[0]:.1f}, {p0[1]:.1f}), lâché -> PERDUE")

    def _reidentifier(self, t, protegee, affectation):
        """La cible a disparu, puis un véhicule NOUVEAU (piste créée après sa disparition) apparaît près de l'endroit
        où elle devrait être, avec la MÊME apparence : c'est elle (une cible mal détectée repart sous un nouveau numéro).
        Jamais pour un véhicule déjà suivi avant sa disparition, et pas en cas d'ambiguïté."""
        p = self.pistes[protegee]
        absence = t - p.dernier_vu
        sig_p = getattr(p, "sig", None)
        if absence < 0.4 or sig_p is None or absence > ABSENCE_REPRISE_MAX:
            return                                   # au-delà de ABSENCE_REPRISE_MAX : PERDUE, il faut recliquer
        if getattr(p, "personne", False):
            r0, r1, rmax = RAYON_REPRISE_PIETON
            rayon = min(r0 + r1 * absence, rmax)
        else:
            rayon = min(4.0 + 2.0 * absence, RAYON_REPRISE_MAX)      # mieux vaut « PERDUE » que suivre une autre voiture
        v_fiable = float(np.linalg.norm(p.fiable[2])) if p.fiable is not None else float(np.linalg.norm(p.kf.vitesse))
        # cible rapide (voiture lancée) : zone plus grande, mais seulement pour une couleur quasi identique
        rayon_rapide = rayon if getattr(p, "personne", False) else min(rayon + 0.6 * v_fiable * absence, 15.0)
        candidats = []
        if t - getattr(self, "_t_diag", 0.0) > 0.5:                # diagnostic : pourquoi une piste n'est pas reprise
            self._t_diag = t
            morceaux = []
            for pid, q in self.pistes.items():
                if pid == protegee or q.dernier_vu != t:
                    continue
                da_ = distance_apparence(sig_p, getattr(q, "sig", None))
                dp_ = float(np.linalg.norm(q.kf.position - p.kf.position))
                comp = self._compatible(p, {"personne": getattr(q, "personne", None), "taille_px": getattr(q, "taille_px", None)}, absence)
                morceaux.append(f"#{pid} age {t - q.t_creation:.1f}s coex {getattr(q, 'coexiste', 0)} app {da_:.2f} dist {dp_:.1f}m compat {int(comp)}")
            log(f"[reprise] cible #{protegee} absente {absence:.1f}s (rayon {rayon:.0f} m) : " + ("; ".join(morceaux) or "aucune piste vue"))
        for pid, q in self.pistes.items():
            sig_q = getattr(q, "sig", None)
            if pid == protegee or q.dernier_vu != t or sig_q is None:
                continue
            ancienne = q.t_creation <= p.t_creation or getattr(q, "coexiste", 0) > COEXISTENCE_MAX
            if ancienne:
                # piste qui existait déjà : on ne la reprend que si elle est quasi identique (couleur) ET exactement là où
                # la cible devrait être (dans un virage, la détection de la cible part souvent sur une autre piste)
                if distance_apparence(sig_p, sig_q) > SEUIL_IDENTIQUE or float(np.linalg.norm(q.kf.position - p.kf.position)) > min(3.0 + 2.0 * absence, 8.0):
                    continue
            if not self._compatible(p, {"personne": getattr(q, "personne", None), "taille_px": getattr(q, "taille_px", None)}, absence):
                continue
            da = distance_apparence(sig_p, sig_q)
            dp = float(np.linalg.norm(q.kf.position - p.kf.position))
            # après une longue absence, on n'accepte plus qu'une couleur quasi identique (les règles plus souples se trompaient de voiture)
            if absence > ABSENCE_REPRISE_SOUPLE and da > SEUIL_IDENTIQUE:
                continue
            # et toujours comparée à l'empreinte de RÉFÉRENCE (prise au choix de la cible) : l'empreinte courante peut avoir dérivé
            if distance_apparence(getattr(p, "sig_ref", None), sig_q) > SEUIL_REFERENCE:
                continue
            if not getattr(p, "personne", False) and not self._pres_de_la_prevision(p, {"pos": np.asarray(q.kf.position)}, t):
                continue                                       # mêmes règles qu'une détection : pas de côté, pas de recul, pas une garée
            if (da <= SEUIL_REID and dp <= rayon) or (da <= SEUIL_DOUBLON and dp <= RAYON_DOUBLON and absence <= 2.0) or (da <= SEUIL_IDENTIQUE and dp <= rayon_rapide):
                candidats.append((da + 0.02 * dp, da, dp, pid))
        if not candidats:
            return
        candidats.sort()
        if len(candidats) > 1 and candidats[1][0] < 1.3 * candidats[0][0] + 0.05:
            return                                                                  # deux candidats plausibles : on ne choisit pas
        _, da, dp, qid = candidats[0]
        q = self.pistes[qid]
        j = next((j for j, pid in self.det_vers_piste.items() if pid == qid), None)
        if j is None:
            return
        p.kf.x[:2] = q.kf.position                       # la position vient de la mesure, la vitesse de l'ancien suivi
        sigma = max(q.kf.ecart_type_position(), 1.0)
        p.kf.P[:2, :2] = np.eye(2) * sigma ** 2
        p.kf.P[:2, 2:] = 0.0
        p.kf.P[2:, :2] = 0.0
        p.kf.P[2:, 2:] = np.eye(2) * max(2.0 ** 2, float(p.kf.P[2, 2]))
        p.kf.t = t
        p.dernier_vu = t
        p.n_obs += 1
        p.historique.append((t, q.kf.position.copy()))
        p.fiable = (t, p.kf.position.copy(), p.kf.vitesse.copy())
        p.sig = 0.7 * sig_p + 0.3 * q.sig
        if getattr(q, "tid", None) is not None:
            p.tid = q.tid                                # la cible continue sous le numéro d'image de la piste reprise
        del self.pistes[qid]
        affectation.pop(qid, None)
        affectation[protegee] = j
        self.det_vers_piste[j] = protegee
        self.dist_app_cible = da
        self.evenement_reid = (protegee, absence, da, dp)
        self.n_reid += 1


class ControleurManuel(sc.ControleurSuivi):
    """Même asservissement que ControleurSuivi (PID lacet / distance / altitude, Kalman), mais :
    - pas d'acquisition automatique, pas de relais : la cible est une piste choisie par l'utilisateur ;
    - cible PERDUE : vol stationnaire (et non plus un lacet vers une position qui dérive)."""

    def __init__(self, hauteur=sc.HAUTEUR_VOL, distance=sc.DISTANCE_SUIVI, vitesse_max=sc.VITESSE_MAX):
        super().__init__(hauteur, distance, vitesse_max, cible_approx=None)
        self.banque = BanqueIdentifiee()
        self.etat = "STATIONNAIRE"
        self.z_cible = 1.0                                            # z (NED) du centre de la cible : mis à jour par les mesures
        self.t_relache = T_PERDUE_RELACHE

    # --- choix / abandon de la cible ---
    def choisir(self, pid):
        self.cible_id = pid
        self.pid_lacet.reinitialiser()
        self.pid_distance.reinitialiser()
        self.etat = "SUIVI"
        self.visible = True

    def relacher(self):
        self.cible_id = None
        self.pid_lacet.reinitialiser()
        self.pid_distance.reinitialiser()
        self.etat = "STATIONNAIRE"
        self.visible = False

    def remettre_a_zero(self):
        """Après un atterrissage : plus d'ordre en mémoire."""
        self.relacher()
        self.vitesse_precedente = np.zeros(3)
        self.taux_precedent = 0.0
        self.t_precedent = None

    @property
    def arret_complet(self):
        return float(np.linalg.norm(self.vitesse_precedente[:2])) < 0.2 and abs(self.taux_precedent) < 0.02

    def _maj_z(self, affectation, detections):
        j = affectation.get(self.cible_id)
        if j is not None:
            self.z_cible = 0.5 * self.z_cible + 0.5 * float(detections[j]["pos"][2])

    # --- sans cible : on regarde seulement (les pistes continuent d'être suivies) ---
    def observer(self, t, pos, detections):
        self.t_precedent = t
        affectation = self.banque.mettre_a_jour(t, pos, detections, protegee=self.cible_id)
        self._maj_z(affectation, detections)
        return affectation

    # --- un cycle de contrôle ---
    def etape(self, t, pos, R, detections, vitesse_drone=None):
        dt = 0.3 if self.t_precedent is None else max(0.05, t - self.t_precedent)
        self.t_precedent = t
        lacet = math.atan2(R[1, 0], R[0, 0])
        if vitesse_drone is None:
            vitesse_drone = self.vitesse_precedente
        vd_voulue = float(np.clip(0.7 * (-self.hauteur - pos[2]), -sc.VITESSE_VERTICALE_MAX, sc.VITESSE_VERTICALE_MAX))

        affectation = self.banque.mettre_a_jour(t, pos, detections, protegee=self.cible_id)
        self._maj_z(affectation, detections)
        piste = self.banque.pistes.get(self.cible_id)
        if piste is None:                                             # pas de cible : stationnaire (freinage doux)
            self.visible = False
            self.etat = "STATIONNAIRE"
            self.cible_id = None
            return self._sortie(dt, np.array([0.0, 0.0, vd_voulue]), 0.0, None, 0.0, 0.0)

        sans_mesure = t - piste.dernier_vu
        self.visible = self.cible_id in affectation
        evenement = None
        if sans_mesure < sc.T_SUIVI_OK:
            self.etat = "SUIVI"
        elif sans_mesure < sc.T_OCCLUSION:
            self.etat = "OCCLUSION"
        elif sans_mesure < self.t_relache:
            self.etat = "PERDUE"
        else:                                                         # perdue depuis trop longtemps : on relâche la cible
            self.relacher()
            sortie = self._sortie(dt, np.array([0.0, 0.0, vd_voulue]), 0.0, None, 0.0, 0.0)
            sortie["evenement"] = "relachee"
            return sortie

        p_cible, v_cible = piste.kf.position, piste.kf.vitesse
        rel = p_cible - pos[:2]
        d = max(float(np.linalg.norm(rel)), 0.5)
        los = rel / d
        erreur_lacet = sc.angle_normalise(math.atan2(rel[1], rel[0]) - lacet)

        if self.etat == "PERDUE":                                     # vol stationnaire : on n'ira pas chercher une position qui dérive
            taux, v_avant = 0.0, 0.0
            self.pid_lacet.reinitialiser()
            self.pid_distance.reinitialiser()
        else:
            # Une piste toute neuve a une vitesse de Kalman pas encore fiable (une voiture GARÉE y paraît rouler) :
            # l'anticipation par la vitesse de la cible monte progressivement avec le nombre de mesures (4 -> 10).
            rampe = float(np.clip((piste.n_obs - 4) / 6.0, 0.0, 1.0))
            vmax_c = min(sc.VITESSE_PLAUSIBLE, piste.kf.vitesse_plausible or sc.VITESSE_PLAUSIBLE)
            v_cible_eff = np.clip(v_cible, -vmax_c, vmax_c) * rampe
            v_rel = v_cible_eff - vitesse_drone[:2]
            taux_ligne_de_visee = (rel[0] * v_rel[1] - rel[1] * v_rel[0]) / d ** 2
            poids = 1.0 if sans_mesure < 2.0 else float(np.clip(1.0 - (sans_mesure - 2.0) / 4.0, 0.0, 1.0))
            taux = self.pid_lacet.calculer(erreur_lacet, dt) + 0.8 * poids * taux_ligne_de_visee
            v_avant = self.pid_distance.calculer(d - self.distance, dt) + poids * float(np.dot(v_cible_eff, los))
            v_avant += RATTRAPAGE * max(0.0, d - self.distance - 5.0)    # la cible s'échappe (démarrage brusque) : on rattrape plus fort
            if v_avant > 0:                                           # pas de ruée de côté ; mais RECULER reste toujours permis
                v_avant *= float(np.clip(1.0 - abs(erreur_lacet) / math.radians(110), 0.0, 1.0))
            v_avant = float(np.clip(v_avant, -sc.VITESSE_RECUL, self.vitesse_max))
        horizontal = v_avant * los
        if self.etat != "PERDUE" and getattr(self, "par_arriere", True):
            # POURSUITE PAR L'ARRIÈRE : le point visé est à « distance » m derrière la voiture, dans l'axe de SA route
            # (et non sur la ligne drone -> voiture) : la caméra regarde le long de la rue, pas à travers les maisons.
            vn = float(np.linalg.norm(v_cible_eff))
            if vn > VITESSE_ARRIERE_MIN:
                u = v_cible_eff / vn
                ua = getattr(self, "u_arriere", None)
                if ua is None or getattr(self, "u_arriere_id", None) != self.cible_id:
                    ua = u
                else:                                                 # direction lissée (~0,8 s) : pas d'à-coups
                    ua = ua + min(1.0, dt / 0.8) * (u - ua)
                    ua = ua / max(float(np.linalg.norm(ua)), 1e-6)
                self.u_arriere, self.u_arriere_id = ua, self.cible_id
                h = poids * v_cible_eff + GAIN_ARRIERE * ((p_cible - self.distance * ua) - pos[:2])
                n = float(np.linalg.norm(h))
                if n > self.vitesse_max:
                    h = h * (self.vitesse_max / n)
                horizontal = h
        sortie = self._sortie(dt, np.array([horizontal[0], horizontal[1], vd_voulue]), taux, p_cible,
                              d, math.degrees(erreur_lacet), v_cible)
        sortie["evenement"] = evenement
        return sortie


# ------------------------------------------------------------
# Enregistrement des suivis : journal CSV + images annotées
# ------------------------------------------------------------
class Enregistreur:
    COLONNES = ["temps_s", "phase", "cible", "vue", "sans_mesure_s", "n_det", "n_pistes", "drone_nord", "drone_est", "hauteur_m",
                "vitesse_drone", "ordre_nord", "ordre_est", "ordre_vit", "taux_lacet_deg", "cible_nord", "cible_est",
                "cible_vit_kf", "cible_vit_brute", "n_obs", "distance_m", "erreur_lacet_deg", "d_obstacle_m", "bloque_carte",
                "ms_image", "ms_yolo", "ms_cycle", "dist_apparence", "n_reid", "taille_px_cible",
                "feuillage", "montee_m", "n_faux_fixes"]

    def __init__(self, dossier):
        self.dossier = dossier
        os.makedirs(os.path.join(dossier, "images"), exist_ok=True)
        self.fichier = open(os.path.join(dossier, "journal.csv"), "w", newline="", encoding="utf-8")
        self.ecrivain = csv.writer(self.fichier)
        self.ecrivain.writerow(self.COLONNES)
        self.n_images = 0
        self.file = queue.Queue(maxsize=200)
        self.fil = threading.Thread(target=self._ecrire_images, daemon=True)     # le disque ne ralentit pas la boucle de vol
        self.fil.start()

    def _ecrire_images(self):
        while True:
            element = self.file.get()
            if element is None:
                return
            try:
                cv2.imwrite(element[0], element[1], [cv2.IMWRITE_JPEG_QUALITY, 70])
            except Exception:
                pass

    def ligne(self, valeurs):
        ligne = []
        for c in self.COLONNES:
            v = valeurs[c]
            ligne.append(v if isinstance(v, (str, int)) else f"{float(v):.3f}")
        self.ecrivain.writerow(ligne)
        self.fichier.flush()

    def image(self, canvas):
        self.n_images += 1
        try:
            self.file.put_nowait((os.path.join(self.dossier, "images", f"{self.n_images:05d}.jpg"), canvas))
        except queue.Full:
            pass

    def fermer(self):
        self.file.put(None)
        self.fil.join(timeout=30)
        self.fichier.close()


# ------------------------------------------------------------
# Le pilote : le seul à parler à AirSim
# ------------------------------------------------------------
class Pilote:
    def __init__(self, args, partage):
        self.args = args
        self.partage = partage
        self.phase = "AU_SOL"                    # AU_SOL, DECOLLAGE, VOL, ATTERRISSAGE
        self.sous_phase = 0
        self.t_phase = 0.0
        self.quitter = False
        self.freinage = False                    # freinage doux après ARRETER LE SUIVI
        self.signe_lacet = 1.0
        self.lacet_calibre = False
        self.client = None
        # La circulation de la ville roule à 8-14 m/s : les réglages de suivi_cible.py (6 m/s, 3 m/s², vitesse « plausible »
        # 8 m/s) laissent partir ces voitures. Valeurs modifiables en ligne de commande.
        sc.ACCELERATION_MAX = args.accel_max
        sc.VITESSE_PLAUSIBLE = args.vitesse_plausible
        self.classes = list(sc.CLASSES_COCO) + ([0] if args.pietons else [])       # COCO : 0 = personne
        self.mot_cible = "véhicule ou piéton" if args.pietons else "véhicule"
        if args.pietons:
            sec.D_ARRET, sec.D_RALENTI = 3.5, 4.0      # vitesses < 4 m/s : marges plus courtes (lampadaires, arbres le long du trottoir)
            sc.DUREE_MEMOIRE_GAREES = 0.0       # un piéton lent n'est pas une « voiture garée » à mémoriser
        self.ctrl = ControleurManuel(args.hauteur, args.distance, args.vitesse_max)
        self.ctrl.par_arriere = not getattr(args, "sans_arriere", False)
        self.ctrl.banque.seuil_app = args.seuil_apparence
        self.ctrl.banque.conf_normale = args.confiance
        self.ctrl.banque.reidentification = not args.sans_reidentification
        self.ctrl.t_relache = args.perdue_relache
        self.dernier_instantane = None
        self.numero = 0
        self.durees = deque(maxlen=6)
        self.positions = deque(maxlen=4)
        self.dernier_msg_obstacle = 0.0
        self.bonus_h, self.t_obstacle = 0.0, 0.0                       # v11 : hauteur ajoutée pour passer au-dessus des branches
        self.point_depart = None                                      # v11 : (Nord, Est) où le drone est posé au départ
        self.prochaine_recherche_scriptee = 0.0
        self.info_ordre = {"d_obstacle": 30.0, "bloque": False}
        self.vitesse_mesuree = 0.0
        self.enreg = None
        self.rendu = None
        self.dernier_affichage = 0.0
        self.essais_decollage = 0
        self.t_dernier_essai = 0.0
        self.t_debut_decollage = 0.0
        self.capteur = None
        self.numero_capture = 0

    # ----- démarrage -----
    def _initialiser(self):
        import airsim
        import torch
        from ultralytics import YOLO
        import planificateur as pl
        self.airsim, self.pl = airsim, pl
        self.partage.dire("Chargement de YOLO...")
        self.appareil = 0 if torch.cuda.is_available() else "cpu"
        self.modele = YOLO(getattr(self.args, "modele", None) or sc.MODELE)
        log(f"Détecteur : {getattr(self.args, 'modele', None) or sc.MODELE}")
        # v10 : le suiveur d'image (BoT-SORT) ne renvoie que les boîtes rattachées à ses pistes ; il JETTE des voitures que
        # YOLO a pourtant vues (vérifié : 26 boîtes sur 55, dont la cible). On garde une copie des boîtes de YOLO AVANT le
        # suiveur (ce rappel est enregistré avant le sien, donc appelé avant) : les boîtes jetées sont rajoutées, sans numéro.
        self.boites_brutes = None
        def _garder_boites(predictor):
            try:
                b = predictor.results[0].boxes
                self.boites_brutes = (b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist())
            except Exception:
                self.boites_brutes = None
        self.modele.add_callback("on_predict_postprocess_end", _garder_boites)

        self.navigation = self.origine_nav = None
        if not self.args.sans_securite and os.path.exists(sc.FICHIER_CARTE):
            self.navigation, self.origine_nav = pl.preparer_navigation(np.load(sc.FICHIER_CARTE))
            log("Sécurité par la carte : activée")
        else:
            log("Sécurité par la carte : DÉSACTIVÉE (pas de carte ou option --sans-securite)")

        self.partage.dire("Connexion à AirSim...")
        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()
        try:
            self.client.simGetImages([airsim.ImageRequest(sc.NOM_CAMERA, airsim.ImageType.Scene, False, False)])
        except Exception as erreur:
            raise RuntimeError(f"Caméra '{sc.NOM_CAMERA}' introuvable ({erreur}). Vérifie settings.json.")
        self.client.enableApiControl(True)
        self.client.armDisarm(True)
        if self.args.depart_drone is not None:
            n, e = self.args.depart_drone
            cap = math.radians(self.args.cap_depart)
            self.client.simSetVehiclePose(airsim.Pose(airsim.Vector3r(float(n), float(e), -5.0),
                                                      airsim.to_quaternion(0.0, 0.0, cap)), True)
            time.sleep(3.0)                                           # le drone se pose à cet endroit
            log(f"Drone téléporté en Nord {n:.0f}, Est {e:.0f}, cap {self.args.cap_depart:.0f}°")
        p0 = self.client.simGetVehiclePose().position
        self.point_depart = (float(p0.x_val), float(p0.y_val))
        log(f"Point de départ : Nord {self.point_depart[0]:.1f}, Est {self.point_depart[1]:.1f} (bouton RETOUR AU DEPART)")
        couleur, _, _ = sc.lire_images(self.client, airsim, self.args.profondeur_front)
        self.K = pc.matrice_intrinseque(couleur.shape[1], couleur.shape[0])
        self.modele(couleur, device=self.appareil, verbose=False)     # échauffement de YOLO
        self.reference_collision = self.client.simGetCollisionInfo().time_stamp
        if self.args.rapide:
            self.capteur = Capteur(airsim, self.args.profondeur_front, alterner=self.args.profondeur_alternee)
            self.capteur.start()
            log("Lecture des images en parallèle (--rapide)")
        if not self.args.sans_enregistrement:
            self.enreg = Enregistreur(os.path.join("pilote_vols", "pilote_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")))
            self.rendu = Interface(self.partage, 1.0)
            log(f"Enregistrement des suivis (journal + images) : {self.enreg.dossier}")
        self.partage.dire("Prêt : appuie sur DECOLLER (T).")
        if getattr(self.args, "essai", None):
            log(f"[essai] voiture {self.args.essai}, suivi de {self.args.duree_essai:.0f} s : décollage automatique")
            self.partage.commandes.put(("decoller",))

    def zone_interdite(self, p):
        if self.navigation is None:
            return False
        c = self.pl.monde_vers_case(p, self.origine_nav)
        if not all(0 <= c[i] < self.navigation.shape[i] for i in range(3)):
            return False
        return bool(self.navigation[c])

    # ----- exécution -----
    def run(self):
        try:
            self._initialiser()
            self._boucle()
        except Exception as erreur:
            traceback.print_exc()
            self.partage.erreur = f"{type(erreur).__name__}: {erreur}"
            self.partage.dire(f"ERREUR : {erreur}")
        finally:
            self._terminer()
            self.partage.fini.set()

    def _boucle(self):
        erreurs = 0
        while not self.partage.arret.is_set():
            self._traiter_commandes()
            if self.quitter:
                return
            try:
                self._cycle()
                erreurs = 0
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as erreur:
                erreurs += 1
                self.partage.dire(f"Erreur de cycle ({erreurs}/5) : {type(erreur).__name__}: {erreur}")
                if erreurs >= 5:
                    raise
                time.sleep(0.3)

    def _cycle(self):
        airsim = self.airsim
        t_debut = time.time()
        if self.capteur is not None:                                  # mode --rapide : l'image est déjà (presque) prête
            self.numero_capture, mesure = self.capteur.prendre(self.numero_capture)
            couleur, profondeur, profondeur_front, pos, R, rot_cam, t0, t_image = mesure
        else:
            t0 = t_debut
            couleur, profondeur, profondeur_front = sc.lire_images(self.client, airsim, self.args.profondeur_front)
            t_image = time.time()
            pose = self.client.simGetVehiclePose()
            p, q = pose.position, pose.orientation
            pos = np.array([p.x_val, p.y_val, p.z_val])
            R = pc.rotation_depuis_quaternion(q.w_val, q.x_val, q.y_val, q.z_val)
            rot_cam = sc.lire_rotation_camera(self.client, airsim, R)

        # --- détections YOLO et position 3D de chaque véhicule ---
        t_milieu = (t0 + t_image) / 2
        t_avant_yolo = time.time()
        conf_min = min(self.args.confiance, self.args.confiance_cible)
        if self.args.suiveur != "aucun":                               # YOLO + suiveur d'image : chaque boîte garde son numéro d'une image à l'autre
            resultat = self.modele.track(couleur, persist=True, tracker=f"{self.args.suiveur}.yaml", device=self.appareil,
                                         verbose=False, conf=conf_min, classes=self.classes, imgsz=self.args.imgsz)[0]
        else:
            resultat = self.modele(couleur, device=self.appareil, verbose=False, conf=conf_min, classes=self.classes, imgsz=self.args.imgsz)[0]
        t_apres_yolo = time.time()
        # Le véhicule suivi « clignote » dans YOLO dès qu'il roule (confiance qui passe sous le seuil). Autour de sa position
        # prévue, et seulement là, on accepte une détection moins sûre si son apparence est celle de la cible.
        piste_c = self.ctrl.banque.pistes.get(self.ctrl.cible_id) if self.ctrl.cible_id is not None else None
        if piste_c is not None:
            attendue = piste_c.kf.position + piste_c.kf.vitesse * (t_milieu - piste_c.kf.t)
            absence_c = t_milieu - piste_c.dernier_vu
            rayon_c = min(6.0 + 2.0 * absence_c, 16.0)
            if getattr(piste_c, "personne", False):
                rayon_c = min(RAYON_REPRISE_PIETON[0] + RAYON_REPRISE_PIETON[1] * absence_c, RAYON_REPRISE_PIETON[2])
        detections, faibles, sans_distance = [], [], []
        n_boites = len(resultat.boxes.conf.tolist())
        classes_det = resultat.boxes.cls.tolist() if hasattr(resultat.boxes, "cls") else [2] * n_boites
        ids_det = resultat.boxes.id.int().tolist() if getattr(resultat.boxes, "id", None) is not None else [None] * n_boites
        tid_c = getattr(piste_c, "tid", None) if piste_c is not None else None
        boites_l, confs_l = resultat.boxes.xyxy.tolist(), resultat.boxes.conf.tolist()
        classes_l, ids_l = list(classes_det), list(ids_det)
        if self.args.suiveur != "aucun" and self.boites_brutes is not None:
            for bb, cb, kb in zip(*self.boites_brutes):
                if cb >= conf_min and all(iou_boites(bb, bt) < 0.5 for bt in boites_l):
                    boites_l.append(bb); confs_l.append(cb); classes_l.append(kb); ids_l.append(None)
        for boite, conf, classe, tid in zip(boites_l, confs_l, classes_l, ids_l):
            faible = conf < self.args.confiance and not (tid is not None and tid == tid_c)   # la boîte de la cible n'est jamais « faible »
            if faible and piste_c is None:
                continue
            x1, y1, x2, y2 = boite
            dist = pc.profondeur_boite(profondeur, boite, (couleur.shape[1], couleur.shape[0]))
            if dist is None:
                if not faible:
                    sans_distance.append(tuple(boite))
                continue
            u, v = (x1 + x2) / 2, y1 + (0.5 if int(classe) == 0 else 0.65) * (y2 - y1)    # piéton : centre du corps
            det = {"pos": pc.position_monde(u, v, dist, self.K, pos, R, sc.INCLINAISON, rot_cam),
                   "conf": conf, "boite": tuple(boite), "sig": signature_apparence(couleur, boite),
                   "personne": int(classe) == 0, "taille_px": math.sqrt(max(x2 - x1, 1.0) * max(y2 - y1, 1.0)), "tid": tid}
            if not faible:
                detections.append(det)
            else:
                ecart = float(np.linalg.norm(det["pos"][:2] - attendue))
                if (ecart <= rayon_c and self.ctrl.banque._compatible(piste_c, det, absence_c)
                        and distance_apparence(getattr(piste_c, "sig", None), det["sig"]) <= self.args.seuil_apparence):
                    faibles.append((ecart, det))
        if faibles:                                                   # au plus UNE détection faible : la plus proche de la prévision,
            ecart, det = min(faibles, key=lambda e: e[0])             # et seulement si aucune détection normale n'est déjà là
            if all(float(np.linalg.norm(d["pos"][:2] - det["pos"][:2])) > 3.5 for d in detections):
                detections.append(det)

        # --- décollage en cours : on avance la séquence ---
        if self.phase == "DECOLLAGE":
            self._avancer_decollage(pos)
        elif self.phase == "RETOUR":
            self._avancer_retour(pos)

        # --- contrôle ---
        ordre = None
        cible_avant = self.ctrl.cible_id
        self.info_ordre = {"d_obstacle": 30.0, "bloque": False}
        if self.phase == "VOL" and (self.ctrl.cible_id is not None or self.freinage):
            # La caméra « suivi » est sur une nacelle : son lacet peut différer de celui du drone (retard de la nacelle
            # après un virage rapide). Le contrôleur doit centrer la cible dans la CAMÉRA, pas devant le nez du drone.
            R_ctrl = R
            if rot_cam is not None:
                avant = rot_cam @ np.array([1.0, 0.0, 0.0])
                self.decalage_camera = math.degrees(math.atan2(avant[1], avant[0]))
                a_ = math.radians(self.decalage_camera)
                R_ctrl = R @ np.array([[math.cos(a_), -math.sin(a_), 0.0], [math.sin(a_), math.cos(a_), 0.0], [0.0, 0.0, 1.0]])
            ordre = self.ctrl.etape(t_milieu, pos, R_ctrl, detections)
            if self.ctrl.banque.evenement_reid is not None:
                pid_r, absence_r, da_r, dp_r = self.ctrl.banque.evenement_reid
                log(f"Cible #{pid_r} retrouvée après {absence_r:.1f} s (même apparence : écart {da_r:.2f}, à {dp_r:.1f} m de la prévision)")
            if ordre.get("evenement") == "relachee":
                self.partage.dire(f"Cible perdue depuis trop longtemps : relâchée. Reclique sur un {self.mot_cible}.")
                self.freinage = True
            self._envoyer_ordre(ordre, pos, R, profondeur_front, t0, profondeur, rot_cam)
            if self.ctrl.cible_id is None and self.freinage and self.ctrl.arret_complet:
                self.client.hoverAsync()                              # arrêté : le drone tient sa position
                self.freinage = False
        else:
            self.ctrl.observer(t_milieu, pos, detections)
        if getattr(self.args, "auto_cible", False) and self.phase == "VOL" and self.ctrl.cible_id is None and not getattr(self, "auto_fait", False):
            self._choisir_auto(t_milieu, pos)
        if getattr(self.args, "auto_cible_scriptee", False) and self.phase == "VOL" and self.ctrl.cible_id is None and not getattr(self, "auto_fait", False):
            self._choisir_scriptee(t_milieu, pos)
        if getattr(self.args, "essai", None) and self.phase == "VOL":
            self._avancer_essai(t_milieu, pos)
        if getattr(self, "retour_lance", False) and self.phase == "AU_SOL" and not self.quitter:
            p_ = self.point_depart
            log(f"[essai] posé à {math.hypot(pos[0] - p_[0], pos[1] - p_[1]):.1f} m du point de départ (N{pos[0]:.1f} E{pos[1]:.1f})")
            self.quitter = True

        # --- collision ---
        info = self.client.simGetCollisionInfo()
        if info.has_collided and info.time_stamp != self.reference_collision:
            self.reference_collision = info.time_stamp
            if self.phase == "VOL":                                   # au sol / au décollage, le contact avec le sol n'est pas une collision
                self.partage.dire(f"COLLISION avec « {info.object_name} » : suivi arrêté, vol stationnaire.")
                self.ctrl.relacher()
                self.freinage = True

        # --- affichage ---
        self.durees.append(time.time() - t_debut)
        self.positions.append((t_milieu, pos.copy()))
        if len(self.positions) >= 2:
            (ta, pa), (tb, pb) = self.positions[0], self.positions[-1]
            self.vitesse_mesuree = float(np.linalg.norm((pb - pa)[:2]) / (tb - ta)) if tb > ta else 0.0
        self.numero += 1
        self._publier(couleur, detections, sans_distance, pos, R, rot_cam)
        self._enregistrer(cible_avant, ordre, pos, len(detections), t0, t_image, t_avant_yolo, t_apres_yolo, t_milieu, t_debut)

    # ----- ordres de vol avec les sécurités -----
    def _points_suivi(self, profondeur, rot_cam):
        """v11 : points vus par la profondeur de la caméra de SUIVI (déjà lue à chaque cycle, inclinée de 25° : elle voit
        jusqu'à ~12° au-dessus de l'horizon, donc les branches à hauteur du drone), dans le repère du drone."""
        if profondeur is None:
            return None
        h, w = profondeur.shape
        f = (w / 2) / math.tan(math.radians(sec.FOV_H / 2))
        u, v = np.meshgrid(np.arange(0, w, 2) + 0.5, np.arange(0, h, 2) + 0.5)
        d = profondeur[::2, ::2]
        ok = np.isfinite(d) & (d > sec.DIST_MIN_VALIDE) & (d < sec.PORTEE)
        if not ok.any():
            return None
        d = d[ok]
        cam = np.stack([d, (u[ok] - w / 2) / f * d, (v[ok] - h / 2) / f * d], axis=-1)
        rc = rot_cam if rot_cam is not None else pc.rotation_camera(sc.INCLINAISON)
        return (cam @ rc.T + pc.DECALAGE_CAMERA).astype(np.float32)

    def _envoyer_ordre(self, ordre, pos, R, profondeur_front, t0, profondeur=None, rot_cam=None):
        vitesse = ordre["vitesse"].copy()
        if profondeur is not None:                               # v14 : part de l'image de suivi masquée par un feuillage tout proche
            d_ = profondeur[::2, ::2]
            ok_ = np.isfinite(d_)
            self.info_ordre["feuillage"] = float(np.mean(d_[ok_] < SEUIL_FEUILLAGE)) if ok_.any() else float("nan")
        if getattr(self.args, "freinage_seul", False):
            # v14b : freinage devant ce que le LiDAR voit (troncs, murs, branches qui ont un volume de collision), SANS montée.
            # Les feuillages (sans volume de collision) ne sont pas vus par le LiDAR : le drone ne freine pas pour eux.
            lidar = sec.lire_lidar(self.client)
            vitesse, d_obstacle = sec.ajuster_vitesse(None, R, vitesse, lidar)      # LiDAR seul (la caméra voit les feuilles)
            self.info_ordre["d_obstacle"] = d_obstacle
            if d_obstacle < 12.0 and t0 - self.dernier_msg_obstacle > 2.0:
                self.dernier_msg_obstacle = t0
                self.partage.dire(f"OBSTACLE à {d_obstacle:.1f} m devant : vitesse limitée à {np.linalg.norm(vitesse[:2]):.1f} m/s")
        if not self.args.sans_evitement and getattr(self.args, "montee_anticipee", False):
            self._montee_anticipee(vitesse, pos, R, t0, profondeur, rot_cam)
        elif not self.args.sans_evitement:
            lidar = sec.lire_lidar(self.client)
            # freinage : LiDAR seul (troncs, grosses branches, murs : ce qui a un volume de collision). Les feuillages n'en ont
            # pas dans AirSimNH : le drone les traverse sans choc ; il ne faut pas freiner pour eux (la voiture s'échapperait).
            vitesse, d_obstacle = sec.ajuster_vitesse(profondeur_front, R, vitesse, lidar)
            # v13 : feuillages vus par la caméra (profondeur de la caméra de suivi) -> on MONTE, juste assez, sans freiner
            ps = self._points_suivi(profondeur, rot_cam)
            pts = ps if lidar is None else (lidar if ps is None else np.vstack([lidar, ps]))
            d_vue = sec.distance_obstacle_lidar(pts, R, vitesse[:2])[0] if pts is not None else sec.PORTEE
            self.info_ordre["d_obstacle"] = min(d_obstacle, d_vue)
            dt_e = min(0.5, max(0.0, t0 - getattr(self, "t_evitement", t0)))
            self.t_evitement = t0
            h_reelle = -float(pos[2])
            if d_vue < D_MONTEE:
                self.t_obstacle = t0
                self.bonus_h = min(max(self.bonus_h, h_reelle - self.args.hauteur + PALIER_MONTEE), BONUS_MAX)
            elif t0 - self.t_obstacle > 1.5:
                self.bonus_h = max(0.0, self.bonus_h - V_REDESCENTE * dt_e)
            self.ctrl.hauteur = self.args.hauteur + self.bonus_h
            if self.ctrl.hauteur - h_reelle > 0.5:
                vitesse[2] = min(vitesse[2], -V_MONTEE)               # repère NED : négatif = vers le haut
            # plus haut, on garde la voiture dans l'image : jamais plus près que 0,7 x hauteur (bas de l'image à 62°)
            self.ctrl.distance = max(self.args.distance, 0.7 * self.ctrl.hauteur)
            if d_obstacle < 12.0 and t0 - self.dernier_msg_obstacle > 2.0:
                self.dernier_msg_obstacle = t0
                self.partage.dire(f"OBSTACLE à {d_obstacle:.1f} m devant : vitesse limitée à "
                                  f"{np.linalg.norm(vitesse[:2]):.1f} m/s")
        if any(self.zone_interdite(pos + vitesse * h) for h in (1.0, 2.0, 3.0)):
            vitesse[:2] = 0.0                                         # zone interdite de la carte : on s'arrête
            self.info_ordre["bloque"] = True
        self.info_ordre["vitesse"] = vitesse.copy()
        self.client.moveByVelocityAsync(float(vitesse[0]), float(vitesse[1]), float(vitesse[2]), sc.DUREE_COMMANDE,
                                        yaw_mode=self.airsim.YawMode(True, float(self.signe_lacet * ordre["taux_lacet_deg"])))

    def _montee_anticipee(self, vitesse, pos, R, t0, profondeur, rot_cam):
        """v14 --montee-anticipee : pas de freinage (les feuillages n'ont pas de volume de collision dans AirSimNH). On cherche
        la plus haute branche vue dans un couloir de +-3 m autour de la route du drone, jusqu'à 25 m devant, et on monte
        AVANT d'y arriver juste au-dessus (+2 m). Les points viennent de la caméra de suivi (déjà lue)."""
        dt_e = min(0.5, max(0.0, t0 - getattr(self, "t_evitement", t0)))
        self.t_evitement = t0
        h_reelle = -float(pos[2])
        ps = self._points_suivi(profondeur, rot_cam)
        cime = None
        v2 = vitesse[:2]
        vn = float(np.linalg.norm(v2))
        if ps is not None and len(ps):
            pw = ps @ R.T                                                # repère monde (NED), centré sur le drone
            u = v2 / vn if vn > 0.5 else np.array([R[0, 0], R[1, 0]]) / max(1e-6, math.hypot(R[0, 0], R[1, 0]))
            le_long = pw[:, 0] * u[0] + pw[:, 1] * u[1]
            cote = np.abs(pw[:, 0] * u[1] - pw[:, 1] * u[0])
            haut = -pw[:, 2]                                             # m au-dessus du drone
            dedans = (le_long > 1.0) & (le_long < D_ANTICIPATION) & (cote < COULOIR_ANTICIPATION) & (haut > -3.0)
            if dedans.any():
                cime = float(haut[dedans].max())
                self.info_ordre["d_obstacle"] = float(le_long[dedans].min())
        if cime is not None:
            self.t_obstacle = t0
            voulu = h_reelle + cime + MARGE_CIME - self.args.hauteur
            self.bonus_h = min(max(self.bonus_h, voulu), BONUS_MAX)
        elif t0 - self.t_obstacle > 1.5:
            self.bonus_h = max(0.0, self.bonus_h - V_REDESCENTE * dt_e)
        self.ctrl.hauteur = self.args.hauteur + self.bonus_h
        if self.ctrl.hauteur - h_reelle > 0.5:
            vitesse[2] = min(vitesse[2], -V_MONTEE)
        self.ctrl.distance = max(self.args.distance, 0.7 * self.ctrl.hauteur)

    # ----- commandes de l'interface -----
    def _traiter_commandes(self):
        while True:
            try:
                c = self.partage.commandes.get_nowait()
            except queue.Empty:
                return
            nom = c[0]
            if nom == "decoller":
                self._cmd_decoller()
            elif nom == "atterrir":
                self._cmd_atterrir()
            elif nom == "retour":
                self._cmd_retour()
            elif nom == "arreter":
                self._cmd_arreter()
            elif nom == "choisir":
                self._cmd_choisir(c[1])
            elif nom == "quitter":
                self.quitter = True
                return

    def _cmd_decoller(self):
        if self.phase != "AU_SOL":
            self.partage.dire("Le drone est déjà en vol.")
            return
        self.reference_collision = self.client.simGetCollisionInfo().time_stamp
        self.t_debut_decollage = time.time()
        self.essais_decollage = 0
        self._lancer_decollage()
        self.phase, self.sous_phase, self.t_phase = "DECOLLAGE", 1, time.time()
        self.partage.dire("Décollage...")

    def _lancer_decollage(self):
        """Arme le drone et lance la montée. Le premier ordre est parfois ignoré par AirSim (drone à peine armé) :
        _avancer_decollage le renvoie tant que le drone n'a pas quitté le sol."""
        self.essais_decollage += 1
        self.t_dernier_essai = time.time()
        self.client.enableApiControl(True)
        self.client.armDisarm(True)
        if self.essais_decollage < 3:
            self.client.takeoffAsync()                                # pas de join : la vidéo reste vivante
        else:
            self.client.moveToZAsync(-4.0, 1.5)                       # dernier recours : montée directe

    def _avancer_decollage(self, pos):
        h = self.args.hauteur
        if self.sous_phase == 1:
            if pos[2] < -2.0 or (time.time() - self.t_phase > 8.0 and pos[2] < -0.8):   # décollé : on monte à la hauteur de vol
                self.client.moveToZAsync(-h, 2.0)
                self.sous_phase, self.t_phase = 2, time.time()
            elif pos[2] > -0.4 and time.time() - self.t_dernier_essai > 3.5 and self.essais_decollage < 3:
                log(f"Le drone n'a pas bougé : nouvelle tentative de décollage ({self.essais_decollage + 1}/3).")
                self._lancer_decollage()
            elif time.time() - self.t_phase > 20.0:
                self.partage.dire("Le décollage n'a pas abouti (drone toujours au sol). Appuie de nouveau sur DECOLLER.")
                self.phase = "AU_SOL"
        elif self.sous_phase == 2:
            if abs(pos[2] + h) < 0.7 or time.time() - self.t_phase > 40.0:
                self.client.hoverAsync().join()
                if not self.lacet_calibre:
                    self.signe_lacet = sc.calibrer_lacet(self.client, self.airsim)
                    self.lacet_calibre = True
                if self.args.aller is not None:                      # va se placer au-dessus d'une rue (par 20 m de haut, au-dessus des arbres)
                    *pts, cap = self.args.aller
                    log(f"Déplacement par {len(pts) // 2} point(s), dernier Nord {pts[-2]:.0f}, Est {pts[-1]:.0f} (cap {cap:.0f}°)...")
                    self.client.moveToZAsync(-20.0, 3.0).join()
                    for i in range(0, len(pts) - 1, 2):
                        self.client.moveToPositionAsync(float(pts[i]), float(pts[i + 1]), -20.0, 4.0).join()
                    self.client.rotateToYawAsync(float(cap)).join()
                    self.client.moveToZAsync(-h, 2.0).join()
                    self.client.hoverAsync().join()
                    log("Arrivé : vol stationnaire.")
                self.phase = "VOL"
                self.ctrl.remettre_a_zero()
                self.freinage = False
                self.partage.dire(f"En vol (hauteur {h:.0f} m) : clique sur un {self.mot_cible} pour le suivre.")

    def _cmd_arreter(self):
        if self.ctrl.cible_id is None:
            self.partage.dire("Aucun suivi en cours.")
            return
        self.ctrl.relacher()
        self.freinage = True
        self.partage.dire("Suivi arrêté : vol stationnaire.")

    def _cmd_choisir(self, pid):
        if self.phase != "VOL":
            self.partage.dire("Décolle d'abord pour choisir une cible.")
            return
        if pid not in self.ctrl.banque.pistes:
            self.partage.dire(f"La cible #{pid} n'est plus suivie : reclique.")
            return
        if self.ctrl.cible_id == pid:
            return
        self.ctrl.choisir(pid)
        self.freinage = False
        self.partage.dire(f"Cible : #{pid}.")

    def _avancer_essai(self, t, pos):
        """Mode --essai NOM : le drone va se placer derrière la voiture NOM (position donnée par AirSim, comme un pilote
        qui amène le drone au bon endroit), la choisit comme un clic, puis la suit avec la caméra SEULE pendant
        --duree-essai secondes, et se pose. La vraie position ne sert plus du tout pendant le suivi."""
        if getattr(self, "t_essai", None) is not None:              # suivi en cours
            if time.time() - self.t_essai >= self.args.duree_essai:
                log(f"[essai] fin : {self.args.duree_essai:.0f} s de suivi écoulées")
                if getattr(self.args, "essai_retour", False) and not getattr(self, "retour_lance", False):
                    self.retour_lance = True
                    log("[essai] RETOUR AU DEPART")
                    self._cmd_retour()
                    return
                if not getattr(self.args, "essai_retour", False):
                    self.quitter = True
            return
        if not hasattr(self, "t_rejoindre"):
            self.t_rejoindre, self.essai_prec = time.time(), None
        if time.time() - self.t_rejoindre > 120.0:
            log("[essai] ÉCHEC : voiture pas rejointe en 120 s")
            self.quitter = True
            return
        try:
            o = self.client.simGetObjectPose(self.args.essai).position
            vrai = np.array([o.x_val, o.y_val])
        except Exception:
            return
        if not np.all(np.isfinite(vrai)):
            return
        prec, self.essai_prec = self.essai_prec, (time.time(), vrai)
        if prec is None or time.time() - prec[0] <= 0.0:
            return
        v = (vrai - prec[1]) / (time.time() - prec[0])
        if np.linalg.norm(v) < 1.0:                                 # voiture arrêtée (stop) : on garde l'ancien cap
            u = getattr(self, "essai_u", np.array([1.0, 0.0]))
        else:
            u = v / np.linalg.norm(v)
            self.essai_u = u
        point = vrai - 20.0 * u                                     # 20 m derrière : la voiture reste dans l'image (pas sous le drone)
        cap = math.degrees(math.atan2(u[1], u[0]))
        ecart = float(np.linalg.norm(point - pos[:2]))
        if ecart > 7.0:
            cmd = v + 0.8 * (point - pos[:2])                        # vitesse de la voiture + rattrapage vers le point
            n_c = float(np.linalg.norm(cmd))
            if n_c > 15.0:
                cmd = cmd * (15.0 / n_c)
            self.client.moveByVelocityAsync(float(cmd[0]), float(cmd[1]), float(np.clip(0.7 * (-self.args.hauteur - pos[2]), -3, 3)),
                                            0.5, yaw_mode=self.airsim.YawMode(False, cap))
            return
        proches = [(float(np.linalg.norm(p.kf.position - vrai)), pid) for pid, p in self.ctrl.banque.pistes.items()
                   if p.dernier_vu == t and p.n_obs >= 3 and not getattr(p, "personne", False)]
        proches = [c for c in proches if c[0] < 4.0
                   and np.linalg.norm(self.ctrl.banque.pistes[c[1]].kf.vitesse - v) < 2.5]   # même vitesse, même direction
        d_voiture = float(np.linalg.norm(vrai - pos[:2]))
        if not proches or np.linalg.norm(v) < 3.0 or not (15.0 <= d_voiture <= 26.0):   # choix seulement à bonne distance                 # on choisit une voiture qui ROULE (comme un utilisateur)
            cmd = v + 0.8 * (point - pos[:2])                        # vitesse de la voiture + rattrapage vers le point
            n_c = float(np.linalg.norm(cmd))
            if n_c > 15.0:
                cmd = cmd * (15.0 / n_c)
            self.client.moveByVelocityAsync(float(cmd[0]), float(cmd[1]), float(np.clip(0.7 * (-self.args.hauteur - pos[2]), -3, 3)),
                                            0.5, yaw_mode=self.airsim.YawMode(False, cap))
            return
        d, pid = min(proches)
        self.t_essai = time.time()
        log(f"[essai] #{pid} choisie = {self.args.essai} (à {d:.1f} m de sa vraie position), rejointe en {self.t_essai - self.t_rejoindre:.0f} s")
        if self.enreg is not None:
            os.makedirs(self.enreg.dossier, exist_ok=True)
            with open(os.path.join(self.enreg.dossier, "essai.txt"), "w", encoding="utf-8") as fe:
                fe.write(f"{self.args.essai};{self.t_essai:.3f};{self.args.duree_essai:.0f};{pid}\n")
        self._cmd_choisir(pid)

    def _choisir_scriptee(self, t, pos):
        """Option d'essai --auto-cible-scriptee : choisit la piste qui est À L'ENDROIT de la voiture scriptée
        (« cible_sky_track »), comme si on avait cliqué dessus. Le suivi lui-même n'utilise ensuite que la caméra."""
        try:
            o = self.client.simGetObjectPose(NOM_VOITURE_SCRIPTEE).position
            vrai = np.array([o.x_val, o.y_val])
        except Exception:
            return
        if not np.all(np.isfinite(vrai)):
            return
        proches = [(float(np.linalg.norm(p.kf.position - vrai)), pid) for pid, p in self.ctrl.banque.pistes.items()
                   if p.dernier_vu == t and p.n_obs >= 3 and not getattr(p, "personne", False)]
        proches = [c for c in proches if c[0] < 4.0]
        if proches:
            d, pid = min(proches)
            self.auto_fait = True
            log(f"[auto-cible-scriptee] #{pid} choisie (à {d:.1f} m de la vraie position de la voiture scriptée)")
            self._cmd_choisir(pid)

    def _choisir_auto(self, t, pos):
        """Option d'essai --auto-cible : choisit UNE fois, tout seul, un véhicule du trafic qui roule (3 à 15 m/s),
        vu à l'instant, à 12-35 m du drone (comme un clic, mais au bon moment). Ensuite plus jamais d'autre choix."""
        candidats = []
        for pid, p in self.ctrl.banque.pistes.items():
            if getattr(p, "personne", False) or p.dernier_vu != t or p.n_obs < 6:
                continue
            v = float(np.linalg.norm(p.kf.vitesse))
            d = float(np.linalg.norm(p.kf.position - pos[:2]))
            if 3.0 <= v <= 15.0 and 10.0 <= d <= 30.0:
                candidats.append((d, pid, v))
        if candidats:
            d, pid, v = min(candidats)
            self.auto_fait = True
            log(f"[auto-cible] #{pid} choisie : {v:.1f} m/s, à {d:.0f} m")
            self._cmd_choisir(pid)

    def _cmd_retour(self):
        """RETOUR AU DEPART : lâche la cible, monte à HAUTEUR_TRANSIT (au-dessus des arbres), rejoint la verticale du point
        de départ, descend et se pose. Se déroule sur plusieurs cycles (la vidéo continue)."""
        if self.phase in ("AU_SOL", "ATTERRISSAGE", "DECOLLAGE"):
            self.partage.dire("RETOUR AU DEPART : le drone doit être en vol.")
            return
        if self.point_depart is None:
            self.partage.dire("Point de départ inconnu.")
            return
        self.ctrl.relacher()
        self.freinage = False
        self.z_transit = -max(HAUTEUR_TRANSIT, self.args.hauteur + self.bonus_h)
        self.client.moveToZAsync(self.z_transit, 3.0)
        self.phase, self.sous_phase, self.t_phase = "RETOUR", 1, time.time()
        self.partage.dire(f"Retour au point de départ : montée à {-self.z_transit:.0f} m...")

    def _avancer_retour(self, pos):
        n, e = self.point_depart
        if self.sous_phase == 1 and (abs(pos[2] - self.z_transit) < 1.0 or time.time() - self.t_phase > 25.0):
            cap = math.degrees(math.atan2(e - pos[1], n - pos[0]))
            self.client.moveToPositionAsync(n, e, self.z_transit, 8.0, yaw_mode=self.airsim.YawMode(False, cap))
            self.sous_phase, self.t_phase = 2, time.time()
            self.partage.dire("Retour au point de départ : trajet au-dessus des arbres...")
        elif self.sous_phase == 2 and (math.hypot(pos[0] - n, pos[1] - e) < 1.5 or time.time() - self.t_phase > 90.0):
            self.client.moveToPositionAsync(n, e, -4.0, 2.5)
            self.sous_phase, self.t_phase = 3, time.time()
            self.partage.dire("Retour au point de départ : descente...")
        elif self.sous_phase == 3 and (pos[2] > -4.7 or time.time() - self.t_phase > 40.0):
            self.client.moveToPositionAsync(n, e, -4.0, 1.0).join()
            if self._atterrir():
                self.bonus_h = 0.0
                self.partage.dire("Drone posé au point de départ. DECOLLER (T) pour repartir.")

    def _cmd_atterrir(self):
        if self.phase == "AU_SOL":
            self.partage.dire("Le drone est déjà au sol.")
            return
        self.ctrl.relacher()
        self.freinage = False
        self._atterrir()

    def _atterrir(self):
        """Atterrissage bloquant (~20 s) : la vidéo est figée pendant ce temps, avec un bandeau."""
        self.phase = "ATTERRISSAGE"
        self.partage.dire("Atterrissage en cours...")
        self._publier_figee("ATTERRISSAGE EN COURS...")
        pose = self.pl.atterrir_proprement(self.client, self.airsim)
        self.reference_collision = self.client.simGetCollisionInfo().time_stamp     # le contact du sol n'est pas une collision
        if pose:
            self.phase = "AU_SOL"
            self.ctrl.remettre_a_zero()
            self.partage.dire("Drone posé. DECOLLER (T) pour repartir.")
        else:
            self.phase = "VOL"
            self.partage.dire("ATTERRISSAGE NON CONFIRMÉ : moteurs laissés actifs. Réessaie ATTERRIR (L).")
        return pose

    # ----- affichage -----
    def _distance_reelle(self, pos, kf_pos):
        """Distance réelle à la voiture de cible_scriptee.py, si elle existe ET si c'est bien la cible suivie."""
        if time.time() < self.prochaine_recherche_scriptee:
            return None
        try:
            obj = self.client.simGetObjectPose(NOM_VOITURE_SCRIPTEE).position
            vrai = np.array([obj.x_val, obj.y_val])
            if not np.all(np.isfinite(vrai)):
                raise ValueError
        except Exception:
            self.prochaine_recherche_scriptee = time.time() + 3.0     # pas de voiture scriptée : on ne redemande pas à chaque cycle
            return None
        if float(np.linalg.norm(vrai - kf_pos)) > 6.0:                # la cible choisie est un autre véhicule
            return None
        return float(np.linalg.norm(vrai - pos[:2]))

    def _etat_affiche(self):
        return self.ctrl.etat if self.phase == "VOL" else self.phase

    def _publier(self, couleur, detections, sans_distance, pos, R, rot_cam):
        cible_id = self.ctrl.cible_id
        boites = []
        for j, d in enumerate(detections):
            pid = self.ctrl.banque.det_vers_piste.get(j)
            boites.append({"box": d["boite"], "pid": pid, "conf": d["conf"], "cible": pid is not None and pid == cible_id})
        for b in sans_distance:
            boites.append({"box": b, "pid": None, "conf": 0.0, "cible": False})

        predite, distance, reelle = None, None, None
        piste = self.ctrl.banque.pistes.get(cible_id) if cible_id is not None else None
        if piste is not None:
            kf = piste.kf.position
            distance = float(np.linalg.norm(kf - pos[:2]))
            reelle = self._distance_reelle(pos, kf)
            if not self.ctrl.visible:                                  # cible cachée : où le filtre pense qu'elle est
                pt = pc.monde_vers_pixel(np.array([kf[0], kf[1], self.ctrl.z_cible]), self.K, pos, R, sc.INCLINAISON, rot_cam)
                if pt is not None:
                    h, w = couleur.shape[:2]
                    predite = {"u": float(pt[0]), "v": float(pt[1]), "dedans": 0 <= pt[0] < w and 0 <= pt[1] < h}

        vitesse = self.vitesse_mesuree
        fps = len(self.durees) / sum(self.durees) if self.durees and sum(self.durees) > 0 else 0.0
        inst = Instantane(image=couleur, boites=boites, predite=predite, phase=self._etat_affiche(), cible_id=cible_id,
                          hauteur=-float(pos[2]), distance=distance, distance_reelle=reelle, vitesse=vitesse, fps=fps,
                          numero=self.numero)
        self.dernier_instantane = inst
        self.partage.publier(inst)

    def _enregistrer(self, cible_avant, ordre, pos, n_det, t0, t_image, t_avant_yolo, t_apres_yolo, t_milieu, t_debut):
        """Journal (une ligne par cycle) et image annotée, tant qu'une cible est suivie ; une ligne de synthèse par seconde
        dans le terminal. C'est ce qui permet d'analyser après coup POURQUOI une cible a été perdue."""
        piste = self.ctrl.banque.pistes.get(cible_avant) if cible_avant is not None else None
        if piste is None or ordre is None:
            return
        brute = sc.ControleurSuivi._vitesse_brute(piste)
        v_cmd = self.info_ordre.get("vitesse", ordre["vitesse"])
        valeurs = {"temps_s": t_milieu, "phase": ordre["etat"], "cible": cible_avant, "vue": int(self.ctrl.visible),
                   "sans_mesure_s": t_milieu - piste.dernier_vu, "n_det": n_det, "n_pistes": len(self.ctrl.banque.pistes),
                   "drone_nord": pos[0], "drone_est": pos[1], "hauteur_m": -pos[2], "vitesse_drone": self.vitesse_mesuree,
                   "ordre_nord": v_cmd[0], "ordre_est": v_cmd[1], "ordre_vit": float(np.linalg.norm(v_cmd[:2])),
                   "taux_lacet_deg": ordre["taux_lacet_deg"], "cible_nord": piste.kf.position[0], "cible_est": piste.kf.position[1],
                   "cible_vit_kf": float(np.linalg.norm(piste.kf.vitesse)), "cible_vit_brute": float("nan") if brute is None else brute,
                   "n_obs": piste.n_obs, "distance_m": ordre["distance"], "erreur_lacet_deg": ordre["erreur_lacet_deg"],
                   "d_obstacle_m": self.info_ordre["d_obstacle"], "bloque_carte": int(self.info_ordre["bloque"]),
                   "ms_image": 1000 * (t_image - t0), "ms_yolo": 1000 * (t_apres_yolo - t_avant_yolo), "ms_cycle": 1000 * (time.time() - t_debut),
                   "dist_apparence": self.ctrl.banque.dist_app_cible, "n_reid": self.ctrl.banque.n_reid,
                   "taille_px_cible": getattr(piste, "taille_px", float("nan")),
                   "feuillage": self.info_ordre.get("feuillage", float("nan")), "montee_m": self.bonus_h,
                   "n_faux_fixes": self.ctrl.banque.n_faux}
        if self.enreg is not None:
            self.enreg.ligne(valeurs)
            if self.dernier_instantane is not None:
                self.enreg.image(self.rendu.composer(self.dernier_instantane))
        if t_debut - self.dernier_affichage >= 1.0:
            self.dernier_affichage = t_debut
            log(f"{ordre['etat']:<9} #{cible_avant} {'vue ' if self.ctrl.visible else 'CACHEE'} | cible {valeurs['cible_vit_kf']:4.1f} m/s (brute "
                f"{'--' if brute is None else f'{brute:4.1f}'}) | drone {self.vitesse_mesuree:4.1f} m/s (ordre {valeurs['ordre_vit']:4.1f}) | "
                f"distance {ordre['distance']:5.1f} m | obstacle {self.info_ordre['d_obstacle']:4.1f} m | "
                f"{valeurs['ms_cycle']:3.0f} ms/cycle | n° image {getattr(self.ctrl.banque.pistes.get(cible_avant), 'tid', '-')} | "
                f"sauts {self.ctrl.banque.n_sauts} | reprises {self.ctrl.banque.n_reid} | refus {self.ctrl.banque.n_refus_distance} | caméra/drone {getattr(self, 'decalage_camera', 0.0):+.0f}° | montée +{self.bonus_h:.1f} m")

    def _publier_figee(self, texte):
        base = self.dernier_instantane or Instantane()
        inst = Instantane(**{k: v for k, v in base.__dict__.items() if k not in ("figee", "phase")})
        inst.phase, inst.figee = self.phase, texte
        inst.cible_id = None
        self.partage.publier(inst)

    # ----- fin de programme -----
    def _terminer(self):
        if self.capteur is not None:
            self.capteur.arret.set()
        if self.enreg is not None:
            try:
                self.enreg.fermer()
                log(f"Enregistrement : {self.enreg.dossier}")
            except Exception:
                traceback.print_exc()
        try:
            if self.client is None:
                return
            if self.phase != "AU_SOL":                                # jamais de moteurs coupés en l'air
                self.ctrl.relacher()
                self._atterrir()
            if self.phase == "AU_SOL":
                self.client.armDisarm(False)
                self.client.enableApiControl(False)
            else:
                log("ATTENTION : le drone n'est pas confirmé posé : moteurs laissés actifs, contrôle API conservé.")
        except Exception:
            traceback.print_exc()
            log("ATTENTION : l'atterrissage final a échoué : le drone reste en vol stationnaire (moteurs actifs).")


# ------------------------------------------------------------
# Interface (fil principal)
# ------------------------------------------------------------
BOUTONS = [("DECOLLER (T)", "decoller", 140), ("ATTERRIR (L)", "atterrir", 140), ("RETOUR AU DEPART (R)", "retour", 205),
           ("ARRETER LE SUIVI (Espace)", "arreter", 245), ("QUITTER (Echap)", "quitter", 150)]


def cercle_pointille(image, centre, rayon, couleur, epaisseur=2, pas=22):
    for a in range(0, 360, 2 * pas):
        cv2.ellipse(image, centre, (rayon, rayon), 0, a, a + pas, couleur, epaisseur, cv2.LINE_AA)


def etiquette(image, texte, x, y, fond, couleur_texte=BLANC, echelle=0.5):
    (w, h), base = cv2.getTextSize(texte, cv2.FONT_HERSHEY_SIMPLEX, echelle, 1)
    y = max(y, h + 4)
    cv2.rectangle(image, (x, y - h - 4), (x + w + 6, y + base - 2), fond, -1)
    cv2.putText(image, texte, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, echelle, couleur_texte, 1, cv2.LINE_AA)


class Interface:
    def __init__(self, partage, echelle=1.5, largeur_image=640, hauteur_image=480):
        self.partage = partage
        self.echelle = echelle
        self.w_img, self.h_img = largeur_image, hauteur_image
        self.largeur = int(round(largeur_image * echelle))
        self.haut_img = int(round(hauteur_image * echelle))
        self.souris = (-1, -1)
        self.clignote = ("", 0.0)
        self.affiche = None                       # l'instantané actuellement à l'écran (celui sur lequel on clique)
        self.quitte = False
        self.fenetre_fermee = False
        self.rectangles = self._calculer_rectangles()

    # ----- géométrie -----
    def _calculer_rectangles(self):
        y0 = HAUTEUR_BANDEAU + self.haut_img + 12
        total = sum(b[2] for b in BOUTONS)
        marge = (self.largeur - total) // (len(BOUTONS) + 1)
        x, rects = marge, []
        for _, nom, l in BOUTONS:
            rects.append((nom, (x, y0, x + l, y0 + 46)))
            x += l + marge
        return rects

    def boite_sous_curseur(self, instantane, x, y):
        """(pid, box) de la boîte SÉLECTIONNABLE sous le pixel (x, y) de la fenêtre, ou None. Si plusieurs se
        recouvrent, la plus petite (la plus au premier plan)."""
        if instantane is None or not (HAUTEUR_BANDEAU <= y < HAUTEUR_BANDEAU + self.haut_img and 0 <= x < self.largeur):
            return None
        xi, yi = x / self.echelle, (y - HAUTEUR_BANDEAU) / self.echelle
        candidats = []
        for b in instantane.boites:
            x1, y1, x2, y2 = b["box"]
            if b["pid"] is not None and x1 <= xi <= x2 and y1 <= yi <= y2:
                candidats.append(((x2 - x1) * (y2 - y1), b))
        if not candidats:
            return None
        b = min(candidats, key=lambda c: c[0])[1]
        return b["pid"], b["box"]

    # ----- souris / clavier -----
    def souris_evenement(self, evenement, x, y, flags, param):
        self.souris = (x, y)
        if evenement != cv2.EVENT_LBUTTONDOWN:
            return
        for nom, (x1, y1, x2, y2) in self.rectangles:
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.action(nom)
                return
        trouve = self.boite_sous_curseur(self.affiche, x, y)
        if trouve is not None:                                        # un clic dans le vide ne fait rien
            self.partage.commandes.put(("choisir", trouve[0]))
            self.clignote = (f"cible{trouve[0]}", time.time())

    def action(self, nom):
        if nom == "quitter":
            self.demander_quitter()
            return
        self.partage.commandes.put((nom,))
        self.clignote = (nom, time.time())

    def demander_quitter(self):
        if not self.quitte:
            self.quitte = True
            self.partage.commandes.put(("quitter",))
            self.partage.dire("Fermeture : atterrissage sûr avant de quitter...")

    def touche(self, k):
        if k in (ord("t"), ord("T")):
            self.action("decoller")
        elif k in (ord("l"), ord("L")):
            self.action("atterrir")
        elif k in (ord("r"), ord("R")):
            self.action("retour")
        elif k == ord(" "):
            self.action("arreter")
        elif k == 27:
            self.action("quitter")

    # ----- dessin -----
    def composer(self, inst):
        E = self.echelle
        canvas = np.zeros((HAUTEUR_BANDEAU + self.haut_img + HAUTEUR_BOUTONS, self.largeur, 3), np.uint8)
        canvas[:] = (28, 28, 28)
        if inst is None or inst.image is None:
            cv2.putText(canvas, "Initialisation (YOLO, AirSim)...", (30, HAUTEUR_BANDEAU + 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, BLANC, 2, cv2.LINE_AA)
            self._dessiner_bas(canvas, inst)
            return canvas
        image = cv2.resize(inst.image, (self.largeur, self.haut_img), interpolation=cv2.INTER_LINEAR)
        survol = self.boite_sous_curseur(inst, *self.souris)
        for b in inst.boites:
            x1, y1, x2, y2 = [int(round(c * E)) for c in b["box"]]
            if b["pid"] is None:                                       # détectée mais sans distance : non sélectionnable
                cv2.rectangle(image, (x1, y1), (x2, y2), ORANGE, 1)
                continue
            if b["cible"]:
                cv2.rectangle(image, (x1, y1), (x2, y2), ROUGE, 3)
                etiquette(image, f"#{b['pid']} CIBLE", x1, y1, ROUGE)
            else:
                survole = survol is not None and survol[0] == b["pid"]
                cv2.rectangle(image, (x1, y1), (x2, y2), JAUNE if survole else VERT, 3 if survole else 2)
                etiquette(image, f"#{b['pid']}", x1, y1, (0, 120, 0))
        if inst.predite is not None:                                   # cible cachée : position prédite (pointillés)
            u, v = inst.predite["u"] * E, inst.predite["v"] * E
            ux, vx = int(min(max(u, 12), self.largeur - 13)), int(min(max(v, 12), self.haut_img - 13))
            cercle_pointille(image, (ux, vx), 22, ROUGE, 2)
            cv2.drawMarker(image, (ux, vx), ROUGE, cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
            etiquette(image, "predite" + ("" if inst.predite["dedans"] else " (hors champ)"), ux + 26, vx + 4, (0, 0, 140))
        if inst.figee:
            cv2.rectangle(image, (0, self.haut_img // 2 - 34), (self.largeur, self.haut_img // 2 + 34), (0, 0, 0), -1)
            cv2.putText(image, inst.figee, (30, self.haut_img // 2 + 11), cv2.FONT_HERSHEY_SIMPLEX, 1.0, JAUNE, 2, cv2.LINE_AA)
        canvas[HAUTEUR_BANDEAU:HAUTEUR_BANDEAU + self.haut_img] = image
        self._dessiner_bandeau(canvas, inst)
        self._dessiner_bas(canvas, inst)
        return canvas

    def _dessiner_bandeau(self, canvas, inst):
        couleurs = {"SUIVI": (0, 170, 0), "OCCLUSION": (0, 120, 230), "PERDUE": (0, 0, 200), "STATIONNAIRE": (160, 120, 0),
                    "AU_SOL": (90, 90, 90), "DECOLLAGE": (0, 170, 200), "ATTERRISSAGE": (0, 170, 200)}
        fond = couleurs.get(inst.phase, (90, 90, 90))
        cv2.rectangle(canvas, (0, 0), (self.largeur, HAUTEUR_BANDEAU), (28, 28, 28), -1)
        cv2.rectangle(canvas, (0, 0), (190, 30), fond, -1)
        cv2.putText(canvas, inst.phase, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, BLANC, 2, cv2.LINE_AA)
        if inst.phase == "SUIVI":
            note = f"cible #{inst.cible_id}"
        elif inst.phase == "OCCLUSION":
            note = f"cible #{inst.cible_id} CACHEE : position predite (pointilles)"
        elif inst.phase == "PERDUE":
            note = f"cible #{inst.cible_id} PERDUE : vol stationnaire (reclique sur une cible)"
        elif inst.phase == "STATIONNAIRE":
            note = "clique sur une cible pour la suivre"
        elif inst.phase == "AU_SOL":
            note = "appuie sur DECOLLER (T)"
        else:
            note = ""
        cv2.putText(canvas, sans_accents(note), (200, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, BLANC, 1, cv2.LINE_AA)
        d = "--" if inst.distance is None else f"{inst.distance:4.1f} m (estimee)"
        if inst.distance_reelle is not None:
            d += f" / {inst.distance_reelle:4.1f} m (reelle)"
        ligne = f"Hauteur {inst.hauteur:4.1f} m   |   Distance {d}   |   Vitesse {inst.vitesse:3.1f} m/s   |   {inst.fps:3.1f} img/s"
        cv2.putText(canvas, sans_accents(ligne), (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

    def _dessiner_bas(self, canvas, inst):
        phase = None if inst is None else inst.phase
        actifs = {"decoller": phase == "AU_SOL", "atterrir": phase not in (None, "AU_SOL", "ATTERRISSAGE"),
                  "retour": phase not in (None, "AU_SOL", "ATTERRISSAGE", "DECOLLAGE", "RETOUR"),
                  "arreter": inst is not None and inst.cible_id is not None, "quitter": True}
        for (texte, nom, _), (_, (x1, y1, x2, y2)) in zip(BOUTONS, self.rectangles):
            presse = self.clignote[0] == nom and time.time() - self.clignote[1] < 0.3
            survol = x1 <= self.souris[0] <= x2 and y1 <= self.souris[1] <= y2
            fond = (0, 200, 255) if presse else ((90, 90, 90) if survol else (60, 60, 60))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), fond, -1)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), BLANC if actifs[nom] else GRIS, 1)
            (w, h), _ = cv2.getTextSize(texte, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.putText(canvas, texte, (x1 + (x2 - x1 - w) // 2, y1 + (y2 - y1 + h) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        NOIR if presse else (BLANC if actifs[nom] else GRIS), 1, cv2.LINE_AA)
        texte, t = self.partage.message
        if texte and time.time() - t < 8.0:
            cv2.putText(canvas, sans_accents(texte), (10, self.rectangles[0][1][3] + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        JAUNE, 1, cv2.LINE_AA)

    # ----- boucle -----
    def boucle(self):
        cv2.namedWindow(FENETRE, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(FENETRE, self.souris_evenement)
        while not self.partage.fini.is_set():
            inst = self.partage.lire()
            self.affiche = inst
            if not self.fenetre_fermee:
                cv2.imshow(FENETRE, self.composer(inst))
                k = cv2.waitKey(15) & 0xFF
                if k != 255:
                    self.touche(k)
                if cv2.getWindowProperty(FENETRE, cv2.WND_PROP_VISIBLE) < 1:   # fenêtre fermée par la croix
                    self.fenetre_fermee = True
                    self.demander_quitter()
            else:
                time.sleep(0.1)
        if not self.fenetre_fermee:
            cv2.destroyAllWindows()


def lire_arguments(argv=None):
    p = argparse.ArgumentParser(description="Pilotage interactif avec retour caméra et choix de la cible à la souris")
    p.add_argument("--pietons", action="store_true",
                   help="détecte AUSSI les piétons (cliquables comme les véhicules) ; vol plus bas et plus près par défaut (8 m / 10 m)")
    p.add_argument("--rapide", action="store_true",
                   help="lit les images dans un fil séparé pendant l'analyse de la précédente (plus d'images par seconde)")
    p.add_argument("--hauteur", type=float, default=None, help="hauteur de vol (m) ; 12 par défaut, 8 avec --pietons")
    p.add_argument("--distance", type=float, default=None, help="distance de suivi (m) ; 20 par défaut, 10 avec --pietons")
    p.add_argument("--vitesse-max", type=float, default=12.0,
                   help="vitesse horizontale maximale du drone (m/s) ; 6 dans suivi_cible.py, trop peu pour la circulation")
    p.add_argument("--accel-max", type=float, default=5.0, help="accélération horizontale maximale (m/s²) ; 3 dans suivi_cible.py")
    p.add_argument("--vitesse-plausible", type=float, default=16.0,
                   help="vitesse maximale que le filtre accepte pour une cible (m/s) ; 8 dans suivi_cible.py")
    p.add_argument("--confiance-cible", type=float, default=0.10,
                   help="seuil de confiance YOLO abaissé, appliqué SEULEMENT autour de la position prévue de la cible suivie")
    p.add_argument("--seuil-apparence", type=float, default=SEUIL_APPARENCE,
                   help="écart de couleur maximal (0-1) entre la cible et une détection pour la lui attribuer")
    p.add_argument("--sans-reidentification", action="store_true",
                   help="ne pas retrouver la cible sous un nouveau numéro après une disparition")
    p.add_argument("--sans-enregistrement", action="store_true", help="n'enregistre ni journal ni images des suivis")
    p.add_argument("--confiance", type=float, default=None, help="seuil de confiance de YOLO ; 0,25 par défaut, 0,20 avec --pietons")
    p.add_argument("--depart-drone", nargs=2, type=float, default=None, metavar=("NORD", "EST"),
                   help="téléporte le drone à ce point avant de commencer (ex. 14 100 : l'avenue)")
    p.add_argument("--cap-depart", type=float, default=90.0, help="cap du drone après la téléportation (0 = Nord, 90 = Est)")
    p.add_argument("--perdue-relache", type=float, default=T_PERDUE_RELACHE,
                   help="secondes sans mesure avant de relâcher une cible perdue")
    p.add_argument("--profondeur-alternee", action="store_true",
                   help="avec --rapide : image de profondeur une fois sur deux (plus d'images par seconde)")
    p.add_argument("--imgsz", type=int, default=640, help="taille de l'image donnée à YOLO (960 : voit plus loin, plus lent)")
    p.add_argument("--suiveur", choices=["botsort", "bytetrack", "aucun"], default="botsort",
                   help="suiveur d'image d'Ultralytics qui numérote les boîtes (aucun = ancien comportement)")
    p.add_argument("--aller", nargs="+", type=float, default=None, metavar="N E ... CAP",
                   help="après le décollage, va se placer en vol stationnaire à ce point, tourné vers ce cap")
    p.add_argument("--auto-cible-scriptee", action="store_true", help="essai : choisit tout seul la voiture scriptée (cible_sky_track)")
    p.add_argument("--modele", default=None, help="fichier du détecteur YOLO (yolo26n.pt par défaut, yolo26s.pt plus précis)")
    p.add_argument("--essai", default=None, metavar="NOM",
                   help="essai automatique : décolle, rejoint la voiture scriptée NOM, la suit --duree-essai s, se pose")
    p.add_argument("--sans-arriere", action="store_true", help="désactive la poursuite par l'arrière (ancien placement sur la ligne de visée)")
    p.add_argument("--essai-retour", action="store_true", help="en mode --essai : à la fin, RETOUR AU DEPART puis atterrissage")
    p.add_argument("--duree-essai", type=float, default=120.0, help="durée du suivi en mode --essai (s)")
    p.add_argument("--auto-cible", action="store_true", help="essai : choisit tout seul le premier véhicule qui roule (une seule fois)")
    p.add_argument("--echelle", type=float, default=1.5, help="agrandissement de l'image dans la fenêtre")
    p.add_argument("--sans-securite", action="store_true", help="désactive l'arrêt devant les zones interdites de la carte")
    p.add_argument("--freinage-seul", action="store_true", help="freine devant les obstacles vus par le LiDAR, sans jamais monter")
    p.add_argument("--montee-anticipee", action="store_true", help="v14 : monte AVANT les feuillages (vus jusqu'à 25 m), juste au-dessus")
    p.add_argument("--sans-evitement", action="store_true", help="désactive le ralentissement devant un obstacle (LiDAR)")
    p.add_argument("--profondeur-front", action="store_true",
                   help="ajoute la caméra de profondeur « front » au LiDAR (cycle plus long)")
    args = p.parse_args(argv)
    if args.hauteur is None:
        args.hauteur = 8.0 if args.pietons else sc.HAUTEUR_VOL
    if args.distance is None:
        args.distance = 10.0 if args.pietons else sc.DISTANCE_SUIVI
    if args.confiance is None:
        args.confiance = 0.20 if args.pietons else sc.SEUIL_CONFIANCE
    return args


def main():
    args = lire_arguments()
    if args.essai and os.path.exists("arret_anciennes_series.txt") and args.duree_essai == 120.0:
        print("arret_anciennes_series.txt présent : essai d'une ancienne série sauté.")
        return
    if args.essai and os.path.exists("arret_serie.txt"):
        print("arret_serie.txt présent : essai sauté.")
        return
    partage = Partage()
    pilote = Pilote(args, partage)
    fil = threading.Thread(target=pilote.run, name="pilote")          # pas « daemon » : il doit finir son atterrissage
    fil.start()
    interface = Interface(partage, args.echelle)
    try:
        interface.boucle()
    except KeyboardInterrupt:
        print("\nCtrl+C : atterrissage sûr avant de quitter...")
        partage.commandes.put(("quitter",))
    while True:                                                       # on attend la fin de l'atterrissage
        try:
            if partage.fini.wait(0.2):
                break
        except KeyboardInterrupt:
            print("Atterrissage en cours : patiente (le drone se pose, puis le programme se ferme).")
    fil.join()
    if partage.erreur:
        print(f"Arrêt sur erreur : {partage.erreur}")
        sys.exit(1)


if __name__ == "__main__":
    main()
