# ============================================================
# securite_profondeur.py : le drone ne fonce pas dans un obstacle pendant le suivi.
#
# À chaque cycle, avant d'envoyer l'ordre de vitesse du suivi, on regarde l'image de profondeur de la caméra
# "front" (horizontale, 160 x 120, champ 90°) et on se demande : « si je continue dans la direction de
# l'ordre, que rencontre-je ? ».
#
#   1. Chaque pixel de l'image devient un point 3D (profondeur + direction du pixel), exprimé dans le monde
#      avec la rotation du drone.
#   2. On ne garde que les points qui sont à la HAUTEUR du drone (écart vertical < 3 m) : le sol, les toits plus bas et
#      les voitures suivies sont ignorés. Un mur, un tronc, un lampadaire ou un feuillage à cette hauteur sont gardés.
#   3. Parmi eux, on garde ceux qui se trouvent sur la trajectoire (devant, à moins de 2,5 m de la droite de vitesse).
#      d_obstacle = distance du plus proche (le 3 % le plus proche, pour ignorer quelques pixels isolés).
#   4. La vitesse est réduite : elle est nulle sous D_ARRET et pleine au-delà de D_ARRET + D_RALENTI. Quand on ralentit,
#      un petit pas de côté est ajouté vers le côté le plus dégagé.
#
# La caméra de profondeur ne voit que ce qui est dessiné à l'écran. Or certains obstacles (vitres, volumes de collision plus
# grands que le bâtiment visible, ex. « Apartment_Square_Tower3 ») sont touchés par le drone alors que la profondeur mesure
# encore 10 m : le LiDAR (« Lidar1 », tir de rayons sur les volumes de collision, 360°) complète donc la mesure. La distance
# retenue est la plus petite des deux. Le LiDAR voit aussi derrière : le recul est vérifié.
# ============================================================

import math

import numpy as np

FOV_H = 90.0
PORTEE = 30.0              # au-delà : considéré libre (m)
DIST_MIN_VALIDE = 1.0      # plus proche : corps du drone (hélices, bras) (m)
ECART_VERTICAL = 3.0       # hauteur utile autour du drone (m)
LARGEUR_COULOIR = 2.5      # demi-largeur du couloir de sécurité autour de la trajectoire (m)
D_ARRET = 5.0              # on s'arrête à cette distance d'un obstacle (m) (en plus du freinage ci-dessous)
D_RALENTI = 7.0            # entre D_ARRET (+freinage) et D_ARRET + D_RALENTI + freinage, on ralentit linéairement
TEMPS_REACTION = 0.8       # s : un drone à 6 m/s parcourt 4,8 m avant de réagir et de freiner
V_PAS_COTE = 1.5           # m/s : pas de côté maximal quand on ralentit
PERCENTILE = 3.0


def _directions(largeur, hauteur):
    f = (largeur / 2) / math.tan(math.radians(FOV_H / 2))
    u, v = np.meshgrid(np.arange(largeur) + 0.5, np.arange(hauteur) + 0.5)
    return (u - largeur / 2) / f, (v - hauteur / 2) / f


_cache = {}


def _distances_points(corps, R, v, percentile):
    """corps : points (N, 3) dans le repère du drone (avant, droite, bas). R : rotation drone -> monde ;
    v : (Nord, Est) de l'ordre. Renvoie (d_devant, d_gauche, d_droite) le long de la direction de marche."""
    vitesse = float(np.linalg.norm(v))
    if corps.shape[0] == 0 or vitesse < 0.2:
        return PORTEE, PORTEE, PORTEE
    monde = corps @ R.T                                              # (Nord, Est, Bas) relatifs au drone
    a_hauteur = np.abs(monde[:, 2]) < ECART_VERTICAL
    if not a_hauteur.any():
        return PORTEE, PORTEE, PORTEE
    pts = monde[a_hauteur][:, :2]
    u = v / vitesse                                                  # direction de marche (vecteur unitaire)
    devant = pts @ u
    lateral = pts[:, 0] * (-u[1]) + pts[:, 1] * u[0]                 # > 0 : à droite de la direction de marche (Nord, Est)
    devant_ok = devant > 0.0

    def plus_proche(masque):
        s = devant[masque & devant_ok]
        return PORTEE if s.size == 0 else float(np.percentile(s, percentile))

    d_devant = plus_proche(np.abs(lateral) < LARGEUR_COULOIR)
    d_droite = plus_proche((lateral >= LARGEUR_COULOIR) & (lateral < 3 * LARGEUR_COULOIR))
    d_gauche = plus_proche((lateral <= -LARGEUR_COULOIR) & (lateral > -3 * LARGEUR_COULOIR))
    return d_devant, d_gauche, d_droite


def distance_obstacle(profondeur, R, v_horizontale):
    """Distance (m) du premier obstacle à la hauteur du drone sur la trajectoire donnée (vu par la caméra de profondeur), et
    distances libres à gauche et à droite de cette trajectoire. profondeur : image DepthPlanar ; R : rotation drone -> monde ;
    v_horizontale : (Nord, Est) de l'ordre de vitesse. Renvoie (d_devant, d_gauche, d_droite)."""
    v = np.asarray(v_horizontale, dtype=float)
    if float(np.linalg.norm(v)) < 0.2 or profondeur is None:
        return PORTEE, PORTEE, PORTEE
    h, w = profondeur.shape
    if (h, w) not in _cache:
        _cache[(h, w)] = _directions(w, h)
    xn, yn = _cache[(h, w)]
    d = profondeur
    valide = np.isfinite(d) & (d > DIST_MIN_VALIDE) & (d < PORTEE)
    if not valide.any():
        return PORTEE, PORTEE, PORTEE
    corps = np.stack([d, xn * d, yn * d], axis=-1)[valide]
    return _distances_points(corps, R, v, PERCENTILE)


def lire_lidar(client, nom="Lidar1"):
    """Nuage de points du LiDAR dans le repère du drone (avant, droite, bas), ou None s'il n'y en a pas."""
    try:
        d = client.getLidarData(lidar_name=nom)
        if len(d.point_cloud) < 3:
            return None
        return np.array(d.point_cloud, dtype=np.float32).reshape(-1, 3)
    except Exception:
        return None


def distance_obstacle_lidar(points, R, v_horizontale):
    """Même chose que distance_obstacle, mais avec le nuage de points du LiDAR (360°, tir de rayons sur les volumes de
    collision). Un point isolé compte (percentile 0) : le nuage est clairsemé."""
    v = np.asarray(v_horizontale, dtype=float)
    if points is None or float(np.linalg.norm(v)) < 0.2:
        return PORTEE, PORTEE, PORTEE
    r = np.linalg.norm(points, axis=1)
    pts = points[np.isfinite(r) & (r > DIST_MIN_VALIDE) & (r < PORTEE)]
    return _distances_points(pts, R, v, 0.0)


def ajuster_vitesse(profondeur, R, vitesse, lidar=None):
    """vitesse : ordre (Nord, Est, Bas). profondeur : image de la caméra « front » (ou None) ; lidar : nuage de points du
    LiDAR dans le repère du drone (ou None). Renvoie (vitesse corrigée, d_devant). La composante verticale n'est pas
    modifiée."""
    out = np.array(vitesse, dtype=float)
    v_h = out[:2]
    vit = float(np.linalg.norm(v_h))
    if vit < 0.2:
        return out, PORTEE
    d_dev, d_gauche, d_droite = PORTEE, PORTEE, PORTEE
    # la caméra ne voit pas derrière : un ordre vers l'arrière n'est vérifié que par le LiDAR
    avant = R[:2, 0]                                                  # direction « avant » du drone dans le plan horizontal
    if profondeur is not None and float(v_h @ avant) >= -0.2 * vit:
        d_dev, d_gauche, d_droite = distance_obstacle(profondeur, R, v_h)
    if lidar is not None:
        dl = distance_obstacle_lidar(lidar, R, v_h)
        d_dev, d_gauche, d_droite = min(d_dev, dl[0]), min(d_gauche, dl[1]), min(d_droite, dl[2])
    freinage = vit * TEMPS_REACTION
    d_stop = D_ARRET + freinage
    facteur = float(np.clip((d_dev - d_stop) / D_RALENTI, 0.0, 1.0))
    if facteur < 1.0:
        u = v_h / vit
        droite = np.array([-u[1], u[0]])                              # vecteur « à droite » de la marche
        cote = 0.0
        if d_droite > d_gauche + 2.0:
            cote = 1.0
        elif d_gauche > d_droite + 2.0:
            cote = -1.0
        out[:2] = v_h * facteur + cote * (1.0 - facteur) * V_PAS_COTE * droite
    return out, d_dev
