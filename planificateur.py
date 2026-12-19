# ============================================================
# planificateur.py : calcule un chemin 3D sans collision avec A*
# à partir de la carte construite par cartographie.py.
#
# Étapes :
#   1. Charger carte_voxels.npy (voxels occupés vus par le LiDAR)
#   2. Préparer la carte de navigation :
#        - retirer le sol (le drone vole assez haut pour l'ignorer)
#        - remplir les colonnes (un bâtiment est plein, pas creux)
#        - prolonger jusqu'au plafond les obstacles dont le sommet est inconnu
#        - gonfler les obstacles (marge de sécurité)
#        - interdire les altitudes trop basses / trop hautes
#   3. Chercher le chemin le plus court avec A* (26 voisins)
#   4. Lisser le chemin (garder seulement les points utiles)
#   5. Afficher le résultat, et voler si --voler est demandé
#
# Convention : coordonnées en mètres dans le repère NED du drone
# (X = Nord, Y = Est, Z = Bas ; Z négatif = vers le haut),
# l'origine étant le point de départ du drone.
#
# Exemples :
#   python planificateur.py
#   python planificateur.py --depart 0 0 -10 --but -20 40 -10
#   python planificateur.py --but -20 40 -10 --voler
# ============================================================

import argparse
import heapq
import math
import time

import numpy as np
import matplotlib.pyplot as plt

# --- Paramètres (modifiables) ---
FICHIER_CARTE = "carte_voxels.npy"
TAILLE_VOXEL = 1.0      # doit être identique à celui de cartographie.py
SOL_IDX = 0             # voxels d'indice z >= 0 : sol (au niveau du départ ou en dessous)
MARGE = 2.0             # marge de sécurité autour des obstacles, en mètres
ALT_MIN = 3.0           # altitude minimale de vol au-dessus du départ, en mètres
ALT_MAX = 40.0          # altitude maximale de vol, en mètres
BORDURE = 4             # cases libres ajoutées autour de la zone cartographiée
REMPLIR_COLONNES = True # remplit chaque bâtiment du sommet observé jusqu'au sol
HAUTEUR_INCERTAINE = 15.0  # au-dessus de cette hauteur (m), le sommet d'un obstacle est
                           # considéré comme INCONNU : la colonne est prolongée jusqu'au plafond.
                           # Mettre 999 pour désactiver cette prudence.
VITESSE_VOL = 2.0       # vitesse de vol pour l'option --voler, en m/s
TOLERANCE_ARRIVEE = 1.0 # distance (m) sous laquelle un point du chemin est considéré atteint
DELAI_BLOCAGE = 3.0     # secondes d'immobilité (hors arrivée) avant de déclarer le drone bloqué
DELAI_ATTERRISSAGE = 120.0  # secondes maximum d'attente pour l'atterrissage
VITESSE_DESCENTE = 1.0     # vitesse de la descente manuelle, en m/s


# ------------------------------------------------------------
# 1. Préparation de la carte de navigation
# ------------------------------------------------------------
def construire_grille(carte):
    """Transforme la liste de voxels en grille 3D de booléens (True = occupé).
    Renvoie la grille et l'indice de la case (0, 0, 0) de la grille dans le monde."""
    # Zone couverte par la grille : l'étendue de la carte + une bordure,
    # et en hauteur : du plafond jusqu'au sol.
    z_haut = -int(math.ceil(ALT_MAX)) - 2     # indice z le plus haut (négatif = haut)
    z_bas = 2                                 # indice z le plus bas (sol)
    origine = np.array([carte[:, 0].min() - BORDURE,
                        carte[:, 1].min() - BORDURE,
                        z_haut], dtype=np.int32)
    maxi = np.array([carte[:, 0].max() + BORDURE,
                     carte[:, 1].max() + BORDURE,
                     z_bas], dtype=np.int32)
    forme = tuple((maxi - origine + 1).tolist())
    occupe = np.zeros(forme, dtype=bool)

    # On ne garde que les obstacles : on retire le sol et ce qui dépasse le plafond
    obstacles = carte[carte[:, 2] < SOL_IDX]
    indices = obstacles - origine
    ok = (indices[:, 2] >= 0)
    indices = indices[ok]
    occupe[indices[:, 0], indices[:, 1], indices[:, 2]] = True
    return occupe, origine


def remplir_colonnes(occupe, origine):
    """Pour chaque colonne (x, y) contenant un obstacle, marque comme occupé tout
    ce qui est SOUS le voxel le plus haut observé, jusqu'au sol.
    Le LiDAR ne voit que les surfaces : sans cela, l'intérieur d'un bâtiment
    paraîtrait libre.

    Prudence : le LiDAR a un champ vertical limité (±20°), donc il voit mal ce qui est
    très au-dessus de son altitude de scan. Si le sommet observé d'une colonne dépasse
    HAUTEUR_INCERTAINE, on ne sait pas où l'obstacle s'arrête : on le prolonge
    jusqu'au plafond, ce qui oblige le chemin à le contourner plutôt qu'à le survoler."""
    nz = occupe.shape[2]
    a_obstacle = occupe.any(axis=2)               # colonnes contenant au moins un voxel
    premier = occupe.argmax(axis=2)               # indice du voxel le plus haut de la colonne
    k = np.arange(nz)[None, None, :]

    # Hauteur du sommet observé de chaque colonne (en mètres au-dessus du départ)
    hauteur_sommet = -(premier + origine[2]) * TAILLE_VOXEL
    incertain = a_obstacle & (hauteur_sommet >= HAUTEUR_INCERTAINE)

    remplissage = a_obstacle[:, :, None] & ((k >= premier[:, :, None]) | incertain[:, :, None])
    return occupe | remplissage


def decaler(tableau, dx, dy, dz):
    """Décale un tableau 3D de (dx, dy, dz) cases, en remplissant de False."""
    resultat = np.zeros_like(tableau)
    nx, ny, nz = tableau.shape

    def tranches(d, n):
        # Tranche source et tranche destination pour un décalage d sur un axe de taille n
        if d >= 0:
            return slice(0, n - d), slice(d, n)
        return slice(-d, n), slice(0, n + d)

    sx, tx = tranches(dx, nx)
    sy, ty = tranches(dy, ny)
    sz, tz = tranches(dz, nz)
    resultat[tx, ty, tz] = tableau[sx, sy, sz]
    return resultat


def gonfler(occupe, rayon_voxels):
    """Élargit chaque obstacle d'une sphère de rayon donné (marge de sécurité)."""
    resultat = occupe.copy()
    r = int(math.ceil(rayon_voxels))
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            for dz in range(-r, r + 1):
                if (dx, dy, dz) != (0, 0, 0) and dx * dx + dy * dy + dz * dz <= rayon_voxels ** 2:
                    resultat |= decaler(occupe, dx, dy, dz)
    return resultat


def preparer_navigation(carte):
    """Enchaîne toutes les étapes de préparation et renvoie la grille de navigation."""
    occupe, origine = construire_grille(carte)
    if REMPLIR_COLONNES:
        occupe = remplir_colonnes(occupe, origine)
    occupe = gonfler(occupe, MARGE / TAILLE_VOXEL)

    # Altitudes interdites : trop près du sol ou au-dessus du plafond.
    # La hauteur d'une case est calculée à partir de son centre.
    indices_z = np.arange(occupe.shape[2]) + origine[2]
    hauteurs = -(indices_z + 0.5) * TAILLE_VOXEL
    interdit = (hauteurs < ALT_MIN) | (hauteurs > ALT_MAX)
    occupe |= interdit[None, None, :]
    return occupe, origine


# ------------------------------------------------------------
# 2. Conversions monde <-> grille
# ------------------------------------------------------------
def monde_vers_case(p, origine):
    return tuple((np.floor(np.array(p) / TAILLE_VOXEL).astype(int) - origine).tolist())


def case_vers_monde(c, origine):
    return (np.array(c) + origine + 0.5) * TAILLE_VOXEL


# ------------------------------------------------------------
# 3. Algorithme A*
# ------------------------------------------------------------
def astar(occupe, depart, but):
    """Cherche le chemin le plus court entre deux cases (déplacements dans 26 directions).
    Renvoie la liste des cases du chemin, ou None s'il n'y en a pas."""
    voisins = [(dx, dy, dz, math.sqrt(dx * dx + dy * dy + dz * dz))
               for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
               if (dx, dy, dz) != (0, 0, 0)]
    nx, ny, nz = occupe.shape
    but_arr = np.array(but)

    def heuristique(c):
        # Distance en ligne droite jusqu'au but : jamais supérieure au coût réel
        return math.sqrt((c[0] - but[0]) ** 2 + (c[1] - but[1]) ** 2 + (c[2] - but[2]) ** 2)

    cout = {depart: 0.0}          # meilleur coût connu pour atteindre chaque case
    parent = {}                   # case précédente sur le meilleur chemin
    ferme = np.zeros(occupe.shape, dtype=bool)
    ouvert = [(heuristique(depart), 0, depart)]
    compteur = 1                  # départage les égalités dans le tas

    while ouvert:
        _, _, courant = heapq.heappop(ouvert)
        if ferme[courant]:
            continue
        ferme[courant] = True
        if courant == but:
            chemin = [courant]
            while chemin[-1] in parent:
                chemin.append(parent[chemin[-1]])
            return chemin[::-1]
        for dx, dy, dz, c in voisins:
            x, y, z = courant[0] + dx, courant[1] + dy, courant[2] + dz
            if not (0 <= x < nx and 0 <= y < ny and 0 <= z < nz):
                continue
            if occupe[x, y, z] or ferme[x, y, z]:
                continue
            nouveau = cout[courant] + c
            voisin = (x, y, z)
            if nouveau < cout.get(voisin, float("inf")):
                cout[voisin] = nouveau
                parent[voisin] = courant
                heapq.heappush(ouvert, (nouveau + heuristique(voisin), compteur, voisin))
                compteur += 1
    return None


# ------------------------------------------------------------
# 4. Lissage du chemin
# ------------------------------------------------------------
def ligne_libre(occupe, a, b):
    """Vrai si le segment droit de a à b ne traverse aucune case occupée."""
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    n = int(math.ceil(np.linalg.norm(b - a) * 2)) + 1     # un test tous les 0,5 voxel
    for t in np.linspace(0, 1, n):
        x, y, z = np.rint(a + (b - a) * t).astype(int)
        if occupe[x, y, z]:
            return False
    return True


def lisser(occupe, chemin):
    """Supprime les points intermédiaires inutiles : depuis chaque point, on saute
    directement au point le plus lointain visible en ligne droite."""
    lisse = [chemin[0]]
    i = 0
    while i < len(chemin) - 1:
        j = len(chemin) - 1
        while j > i + 1 and not ligne_libre(occupe, chemin[i], chemin[j]):
            j -= 1
        lisse.append(chemin[j])
        i = j
    return lisse


# ------------------------------------------------------------
# 5. Affichage
# ------------------------------------------------------------
def afficher(carte, points_chemin, depart, but):
    obstacles = carte[carte[:, 2] < SOL_IDX]
    centres = (obstacles + 0.5) * TAILLE_VOXEL
    hauteur = -centres[:, 2]
    ordre = np.argsort(hauteur)
    chemin = np.array(points_chemin)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Vue de dessus
    ax1.scatter(centres[ordre, 1], centres[ordre, 0], c=hauteur[ordre], s=6,
                cmap="viridis", alpha=0.6)
    ax1.plot(chemin[:, 1], chemin[:, 0], "r-o", label="Chemin planifié")
    ax1.plot(depart[1], depart[0], "g^", markersize=12, label="Départ")
    ax1.plot(but[1], but[0], "b*", markersize=15, label="But")
    ax1.set_xlabel("Est (m)")
    ax1.set_ylabel("Nord (m)")
    ax1.set_title("Vue de dessus")
    ax1.axis("equal")
    ax1.legend()

    # Vue de côté
    ax2.scatter(centres[:, 1], hauteur, c=hauteur, s=6, cmap="viridis", alpha=0.6)
    ax2.plot(chemin[:, 1], -chemin[:, 2], "r-o", label="Chemin planifié")
    ax2.plot(depart[1], -depart[2], "g^", markersize=12)
    ax2.plot(but[1], -but[2], "b*", markersize=15)
    ax2.set_xlabel("Est (m)")
    ax2.set_ylabel("Hauteur (m)")
    ax2.set_title("Vue de côté")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("chemin_planifie.png", dpi=120)
    plt.show()


# ------------------------------------------------------------
# 6. Vol (optionnel)
# ------------------------------------------------------------
def atterrir_proprement(client, airsim):
    """Atterrit, puis attend que le drone soit RÉELLEMENT posé avant de couper les moteurs.

    Méthode : descente manuelle à vitesse constante (moveByVelocityAsync). L'atterrissage
    intégré d'AirSim (landAsync) descend très lentement (environ 15 cm/s, soit plus d'une
    minute depuis 10 m) et son délai par défaut de 60 s peut expirer avant le sol : on ne
    l'utilise qu'en secours si la descente manuelle ne démarre pas.

    Le drone est considéré posé quand il a descendu d'au moins 1 m puis que son altitude
    ne bouge plus depuis 3 s. Alors seulement on renvoie True. Sinon on renvoie False :
    les moteurs ne doivent pas être coupés (le drone tomberait)."""

    def lire():
        etat = client.getMultirotorState()
        return etat, etat.kinematics_estimated.position.z_val

    etat, z0 = lire()
    pose = "posé" if etat.landed_state == airsim.LandedState.Landed else "en vol"
    print(f"  atterrissage : départ à {-z0:.1f} m (état signalé par AirSim : {pose})")

    mode = "manuelle"
    debut = debut_mode = time.time()
    historique = []                                     # (instant, altitude) des 3 dernières s
    dernier_affichage = 0.0

    while time.time() - debut < DELAI_ATTERRISSAGE:
        if mode == "manuelle":
            client.moveByVelocityAsync(0, 0, VITESSE_DESCENTE, 1.0)   # renouvelé à chaque tour
        time.sleep(0.5)
        etat, z = lire()
        maintenant = time.time()
        historique.append((maintenant, z))
        historique = [(t, h) for t, h in historique if maintenant - t <= 3.0]
        descendu = (z - z0) > 1.0                       # le drone a-t-il vraiment descendu ?

        if maintenant - dernier_affichage >= 2.0:       # un affichage toutes les 2 s
            print(f"  descente {mode} : hauteur {-z:.1f} m")
            dernier_affichage = maintenant

        stable = (len(historique) >= 6 and
                  max(h for _, h in historique) - min(h for _, h in historique) < 0.05)
        if stable and descendu:
            print(f"  posé après {maintenant - debut:.0f} s (hauteur {-z:.1f} m)")
            return True

        if mode == "manuelle" and not descendu and maintenant - debut_mode > 8.0:
            print("  La descente manuelle ne démarre pas : essai avec landAsync (lent).")
            mode = "normale"
            client.landAsync()
            debut_mode = maintenant
        elif mode == "normale" and (z - z0) < 0.3 and maintenant - debut_mode > 15.0:
            print("  ECHEC : le drone ne descend pas.")
            break

    print("  ATTENTION : atterrissage non confirmé, moteurs laissés en marche.")
    return False


def voler(points_chemin):
    """Fait suivre le chemin au drone, point par point, en surveillant le vol en continu :
    collision, blocage (drone immobile loin de son but) et délai dépassé."""
    import airsim                                  # importé ici : inutile pour planifier seul

    def position():
        p = client.simGetVehiclePose().position
        return np.array([p.x_val, p.y_val, p.z_val])

    def vitesse():
        v = client.getMultirotorState().kinematics_estimated.linear_velocity
        return float(np.linalg.norm([v.x_val, v.y_val, v.z_val]))

    client = airsim.MultirotorClient()
    client.confirmConnection()
    client.enableApiControl(True)
    client.armDisarm(True)
    probleme = None
    try:
        client.takeoffAsync().join()
        # Horodatage de la dernière collision connue : seules les nouvelles comptent
        reference = client.simGetCollisionInfo().time_stamp

        for i, (x, y, z) in enumerate(points_chemin):
            cible = np.array([x, y, z], dtype=float)
            distance_initiale = np.linalg.norm(cible - position())
            print(f"Point {i + 1}/{len(points_chemin)} : ({x:.1f}, {y:.1f}, {z:.1f}), "
                  f"à {distance_initiale:.0f} m")

            # On envoie l'ordre SANS attendre (pas de .join()) pour pouvoir surveiller le vol
            client.moveToPositionAsync(float(x), float(y), float(z), VITESSE_VOL)
            debut = time.time()
            immobile_depuis = None

            while probleme is None:
                time.sleep(0.2)
                pos = position()
                distance = np.linalg.norm(cible - pos)

                if distance < TOLERANCE_ARRIVEE:                 # 1. point atteint
                    break

                info = client.simGetCollisionInfo()               # 2. nouvelle collision ?
                if info.has_collided and info.time_stamp != reference:
                    probleme = f"collision avec '{info.object_name}'"
                    break

                if vitesse() < 0.2:                               # 3. drone immobile ?
                    if immobile_depuis is None:
                        immobile_depuis = time.time()
                    elif time.time() - immobile_depuis > DELAI_BLOCAGE:
                        probleme = "drone immobile, loin de son but (bloqué ?)"
                        break
                else:
                    immobile_depuis = None

                if time.time() - debut > 3 * distance_initiale / VITESSE_VOL + 10:   # 4. trop long
                    probleme = "délai dépassé"
                    break

            if probleme:
                break

        if probleme:
            client.cancelLastTask()
            client.hoverAsync().join()
            pos = position()
            print(f"ARRÊT : {probleme}")
            print(f"Position à l'arrêt : Nord {pos[0]:.1f}, Est {pos[1]:.1f}, "
                  f"hauteur {-pos[2]:.1f} m")
        else:
            client.cancelLastTask()
            client.hoverAsync().join()                  # stabilise le drone au but
            pos = position()
            print("But atteint.")
            print(f"Position finale : Nord {pos[0]:.1f}, Est {pos[1]:.1f}, "
                  f"hauteur {-pos[2]:.1f} m")
    finally:
        if atterrir_proprement(client, airsim):
            client.armDisarm(False)                     # moteurs coupés seulement une fois posé
            client.enableApiControl(False)


# ------------------------------------------------------------
# Programme principal
# ------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Planification de chemin 3D avec A*")
    parser.add_argument("--depart", nargs=3, type=float, default=[0.0, 0.0, -10.0],
                        metavar=("NORD", "EST", "Z"), help="point de départ (m), Z négatif = haut")
    parser.add_argument("--but", nargs=3, type=float, default=[-20.0, 40.0, -10.0],
                        metavar=("NORD", "EST", "Z"), help="point d'arrivée (m), Z négatif = haut")
    parser.add_argument("--voler", action="store_true", help="fait aussi voler le drone")
    args = parser.parse_args()

    carte = np.load(FICHIER_CARTE)
    print("Carte chargée :", len(carte), "voxels")

    t0 = time.time()
    navigation, origine = preparer_navigation(carte)
    print(f"Carte de navigation prête ({time.time() - t0:.1f} s), "
          f"{navigation.sum()} cases interdites sur {navigation.size}")

    depart_monde, but_monde = np.array(args.depart), np.array(args.but)
    depart = monde_vers_case(depart_monde, origine)
    but = monde_vers_case(but_monde, origine)

    # Vérification : le départ et le but doivent être dans la grille et sur une case libre
    for nom, case in (("départ", depart), ("but", but)):
        if not all(0 <= case[i] < navigation.shape[i] for i in range(3)):
            raise SystemExit(f"Le point de {nom} est hors de la zone cartographiée.")
        if navigation[case]:
            raise SystemExit(f"Le point de {nom} est dans une zone interdite "
                             f"(obstacle, marge de sécurité, altitude trop basse ou trop haute).")

    t0 = time.time()
    chemin = astar(navigation, depart, but)
    if chemin is None:
        raise SystemExit("Aucun chemin trouvé entre le départ et le but.")
    print(f"A* : chemin brut de {len(chemin)} cases trouvé en {time.time() - t0:.1f} s")

    lisse = lisser(navigation, chemin)
    points = [case_vers_monde(c, origine) for c in lisse]
    # On remplace les extrémités par les points demandés (plutôt que le centre des cases)
    points[0], points[-1] = depart_monde, but_monde

    longueur = sum(np.linalg.norm(points[i + 1] - points[i]) for i in range(len(points) - 1))
    droite = np.linalg.norm(but_monde - depart_monde)
    print(f"Chemin lissé : {len(points)} points, {longueur:.0f} m "
          f"(ligne droite : {droite:.0f} m), environ {longueur / VITESSE_VOL:.0f} s de vol")
    for i, p in enumerate(points):
        print(f"  {i}: Nord {p[0]:6.1f}  Est {p[1]:6.1f}  hauteur {-p[2]:5.1f} m")

    if args.voler:
        voler(points)

    afficher(carte, points, depart_monde, but_monde)
