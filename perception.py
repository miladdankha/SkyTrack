# ============================================================
# perception.py : de l'image à la position 3D d'un véhicule.
#
# 1. matrice_intrinseque : "carte d'identité" de la caméra (focale, centre de l'image).
# 2. pixel_vers_direction : un pixel (u, v) devient une direction 3D dans le repère du drone.
# 3. profondeur_boite : distance du véhicule, lue dans l'image de profondeur.
# 4. position_monde : direction + distance -> position du véhicule dans le monde.
# 5. Suivi : relie les détections successives d'un même véhicule (une "piste") et
#    estime sa vitesse, pour savoir s'il roule ou s'il est garé.
#
# Repères (NED) : drone = (avant, droite, bas) ; monde = (Nord, Est, Bas).
# ============================================================

import math

import numpy as np

FOV_H = 90.0                                    # champ de vision horizontal (settings.json)
DECALAGE_CAMERA = np.array([0.3, 0.0, -0.1])    # position de la caméra "front" sur le drone (settings.json)


def rotation_depuis_quaternion(w, x, y, z):
    """Matrice qui fait passer un vecteur du repère du drone au repère du monde."""
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])


def rotation_camera(inclinaison_deg=0.0):
    """Matrice qui fait passer un vecteur du repère de la CAMÉRA (avant = axe optique, droite, bas)
    au repère du DRONE (avant, droite, bas). inclinaison_deg > 0 : caméra penchée vers le bas
    (c'est l'opposé du réglage "Pitch" de settings.json : Pitch = -25 donne une inclinaison de 25)."""
    a = math.radians(inclinaison_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, -s],
                     [0.0, 1.0, 0.0],
                     [s, 0.0, c]])


def rotation_camera_mesuree(R_corps, R_camera_monde, inclinaison_nominale_deg, ecart_max_deg=60.0):
    """Rotation caméra -> drone déduite de l'orientation MESURÉE de la caméra dans le monde
    (simGetCameraInfo) : R_corps.T @ R_camera_monde. Renvoie None si le résultat est absurde
    (écart > ecart_max_deg avec l'inclinaison nominale), pour retomber sur le calcul sans nacelle."""
    rc = R_corps.T @ R_camera_monde
    ref = rotation_camera(inclinaison_nominale_deg)
    cos_angle = (np.trace(ref.T @ rc) - 1.0) / 2.0
    if not np.all(np.isfinite(rc)) or math.degrees(math.acos(max(-1.0, min(1.0, cos_angle)))) > ecart_max_deg:
        return None
    return rc


def matrice_intrinseque(largeur, hauteur, fov_deg=FOV_H):
    """Matrice K de la caméra virtuelle (modèle sans distorsion).
    f = focale en pixels ; (cx, cy) = centre de l'image.
        [ f  0  cx ]
    K = [ 0  f  cy ]
        [ 0  0  1  ]"""
    f = (largeur / 2) / math.tan(math.radians(fov_deg / 2))
    return np.array([[f, 0.0, largeur / 2],
                     [0.0, f, hauteur / 2],
                     [0.0, 0.0, 1.0]])


def pixel_vers_direction(u, v, K, inclinaison_deg=0.0):
    """Direction unitaire (avant, droite, bas), dans le repère du drone, du rayon qui
    passe par le pixel (u, v). Le pixel du centre de l'image donne l'axe optique de la caméra
    (droit devant si la caméra n'est pas inclinée)."""
    d = np.array([1.0, (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]])
    d = d / np.linalg.norm(d)
    return rotation_camera(inclinaison_deg) @ d


def profondeur_boite(profondeur, boite, taille_rgb, portee_max=100.0, part_centrale=0.5):
    """Distance (profondeur planaire, en m) d'un objet détecté.

    profondeur : image de profondeur ; boite : (x1, y1, x2, y2) en pixels de l'image COULEUR ;
    taille_rgb : (largeur, hauteur) de l'image couleur. Les deux images ont le même champ de
    vision mais pas la même taille : on convertit les coordonnées.
    On prend la médiane au CENTRE de la boîte (part_centrale = 50 % de sa taille) : les bords
    contiennent souvent le décor derrière le véhicule. Renvoie None si aucune valeur valide."""
    w_rgb, h_rgb = taille_rgb
    h_d, w_d = profondeur.shape
    x1, y1, x2, y2 = boite
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    demi_l, demi_h = (x2 - x1) * part_centrale / 2, (y2 - y1) * part_centrale / 2
    xa = int(max(0, math.floor((cx - demi_l) * w_d / w_rgb)))
    xb = int(min(w_d, math.ceil((cx + demi_l) * w_d / w_rgb)))
    ya = int(max(0, math.floor((cy - demi_h) * h_d / h_rgb)))
    yb = int(min(h_d, math.ceil((cy + demi_h) * h_d / h_rgb)))
    xb, yb = max(xb, xa + 1), max(yb, ya + 1)               # au moins un pixel
    zone = profondeur[ya:yb, xa:xb]
    valeurs = zone[np.isfinite(zone) & (zone > 0.5) & (zone < portee_max)]
    return float(np.median(valeurs)) if valeurs.size else None


def position_monde(u, v, profondeur_planaire, K, pos, R, inclinaison_deg=0.0, rot_cam=None):
    """Position 3D dans le monde du point vu au pixel (u, v) à la profondeur donnée.
    pos : position du drone dans le monde ; R : rotation drone -> monde ;
    inclinaison_deg : inclinaison de la caméra vers le bas (0 pour la caméra "front").
    rot_cam : (facultatif) rotation caméra -> drone MESURÉE (caméra stabilisée par une nacelle) ;
    quand elle est donnée, elle remplace inclinaison_deg."""
    xn, yn = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
    # profondeur planaire = distance le long de l'axe optique de la caméra
    point_camera = np.array([profondeur_planaire, xn * profondeur_planaire, yn * profondeur_planaire])
    rc = rotation_camera(inclinaison_deg) if rot_cam is None else rot_cam
    point_corps = rc @ point_camera + DECALAGE_CAMERA
    return pos + R @ point_corps


def monde_vers_pixel(point_monde, K, pos, R, inclinaison_deg=0.0, rot_cam=None):
    """Opération inverse : où un point du monde apparaît-il dans l'image ?
    Renvoie (u, v, profondeur) ou None si le point est derrière la caméra."""
    point_corps = R.T @ (np.asarray(point_monde, dtype=float) - pos) - DECALAGE_CAMERA
    rc = rotation_camera(inclinaison_deg) if rot_cam is None else rot_cam
    p = rc.T @ point_corps
    if p[0] < 0.5:
        return None
    return K[0, 2] + K[0, 0] * p[1] / p[0], K[1, 2] + K[1, 1] * p[2] / p[0], float(p[0])


class Suivi:
    """Relie les détections d'images successives : un véhicule détecté près de l'endroit
    où un véhicule de même classe était à l'image précédente appartient à la même piste."""

    def __init__(self, distance_max=6.0):
        self.distance_max = distance_max     # un véhicule ne peut pas "sauter" de plus de 6 m entre deux images
        self.pistes = []

    def mettre_a_jour(self, t, detections):
        """detections : liste de (classe, position_monde). Renvoie l'identifiant de piste de chacune."""
        ids = []
        deja_prises = set()
        for classe, pos in detections:
            meilleure, meilleure_d = None, self.distance_max
            for piste in self.pistes:
                if piste["classe"] != classe or piste["id"] in deja_prises:
                    continue
                d = float(np.linalg.norm(piste["observations"][-1][1] - pos))
                if d < meilleure_d:
                    meilleure, meilleure_d = piste, d
            if meilleure is None:
                meilleure = {"id": len(self.pistes) + 1, "classe": classe, "observations": []}
                self.pistes.append(meilleure)
            meilleure["observations"].append((t, np.array(pos, dtype=float)))
            deja_prises.add(meilleure["id"])
            ids.append(meilleure["id"])
        return ids

    @staticmethod
    def vitesse(piste, min_observations=5, min_duree=2.0):
        """Vitesse horizontale estimée (m/s) par régression linéaire de la position sur le temps.
        Renvoie None s'il y a trop peu d'observations pour conclure."""
        obs = piste["observations"]
        if len(obs) < min_observations or obs[-1][0] - obs[0][0] < min_duree:
            return None
        t = np.array([o[0] for o in obs])
        p = np.array([o[1][:2] for o in obs])                # Nord, Est seulement
        t = t - t.mean()
        pente = (t[:, None] * (p - p.mean(axis=0))).sum(axis=0) / (t ** 2).sum()
        return float(np.linalg.norm(pente))
