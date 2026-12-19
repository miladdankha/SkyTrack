# ============================================================
# trafic_boucle.py : trafic scripté EN BOUCLE pour AirSimNH (quartier résidentiel).
#
# Chaque voiture suit un circuit fermé sur les routes du quartier, sur la voie de DROITE (1,4 m du centre de la route),
# avec des virages arrondis aux carrefours. Le trafic tourne sans fin (Ctrl+C dans la fenêtre pour l'arrêter).
# Pour ne JAMAIS se rentrer dedans :
#   - chaque voiture regarde les 14 m de route devant elle : si une autre voiture s'y trouve, elle ralentit puis s'arrête ;
#   - aux carrefours : une seule voiture à la fois dans le carrefour (réservation, la première arrivée passe) ;
#   - vitesse réduite dans les virages, accélérations et freinages progressifs, arrêt de 2 s au carrefour central (stop).
# La voiture « cible_sky_track » est celle dont le pilote affiche la distance réelle.
# Vérités terrain (écrites en continu) : cible_verite.csv et trafic_verite.csv.
#
# Utilisation (AirSimNH lancé) :  python trafic_boucle.py           (python trafic_boucle.py --simulation : test sans AirSim)
# ============================================================
import argparse, csv, math, os, sys, time
import numpy as np

Z_SOL = 0.2                 # hauteur du sol des routes d'AirSimNH
VOIE = 1.5                  # décalage de la voie de droite par rapport au centre de la route (m)
RAYON_VIRAGE = 5.5          # rayon des virages aux carrefours (m)
CYCLE = 0.05                # 20 mises à jour par seconde
ACC, FREIN = 1.8, 4.0       # accélération / freinage (m/s²)
V_VIRAGE = 3.5              # vitesse dans les virages (m/s)
REGARD = 14.0               # distance surveillée devant chaque voiture (m)
ARRET_STOP = 2.0            # arrêt au carrefour central (s)

# carrefours (Nord, Est) : routes à N -128 / 0 / 128 et E -129 / -1 / 127 (centres de route relevés dans la scène)
NOEUDS = {"A": (-128, -129), "B": (-128, -1), "C": (-128, 127),
          "D": (0, -129),    "E": (0, -1),    "F": (0, 127),
          "G": (128, -129),  "H": (128, -1),  "I": (128, 127)}
# correction d'orientation par modèle (degrés ajoutés au cap de la route) : un modèle dont le maillage n'est pas
# dessiné « vers l'avant » roulerait de travers. Valeurs mesurées avec test_modeles.py.
DECALAGE_CAP = {"Car_01": -90.0, "009_SUV_ISM_NewMat": 0.0, "Vehicle_Police_ISM": 0.0}
FICHIER_ARRET = "stop_trafic.txt"   # si ce fichier apparaît, le trafic s'arrête proprement (utilisé par la série d'essais)
STOP = "E"                  # carrefour central : arrêt obligatoire

# nom, modèle, circuit (fermé), vitesse de croisière (m/s), position de départ le long du circuit (m)
VOITURES = [
    ("cible_sky_track", "Car_01",             "DEFIHG", 7.0, 20.0),
    ("trafic_1",        "Car_01",             "GHIFED", 7.5, 60.0),    # même modèle, même circuit en sens inverse
    ("trafic_2",        "009_SUV_ISM_NewMat", "DABCFE", 6.5, 200.0),
    ("trafic_4",        "Car_01",             "DEFIHG", 6.0, 420.0),   # derrière la cible, même circuit
    ("trafic_5",        "Car_01",             "HEBCFI", 7.5, 330.0),   # (remplace la voiture de police)
    ("trafic_6",        "Car_01",             "ABED",   6.5, 60.0), 
    ("trafic_7",        "Car_01",             "EFIH",   7.0, 140.0),
]
# couleurs : AUCUNE (essai du 8/12 : une voiture repeinte d'une couleur unie est mal suivie, cf. trafic_boucle_avec_couleurs.py)
COULEURS = {}


def circuit(lettres):
    """Liste de points (N, E) de la voie de droite, virages arrondis, échantillonnée tous les 0,2 m ; + caps."""
    P = [np.array(NOEUDS[l], dtype=float) for l in lettres]
    n = len(P)
    dirs = [(P[(i + 1) % n] - P[i]) / np.linalg.norm(P[(i + 1) % n] - P[i]) for i in range(n)]
    droite = lambda u: np.array([-u[1], u[0]])                  # normale à droite (repère Nord/Est)
    coins = []
    for i in range(n):                                          # coin de la voie de droite au carrefour i
        u0, u1 = dirs[i - 1], dirs[i]
        a0 = P[i] + VOIE * droite(u0); a1 = P[i] + VOIE * droite(u1)
        M = np.array([u0, -u1]).T
        if abs(np.linalg.det(M)) < 1e-6:
            coins.append((a0, u0, u1, 0.0)); continue
        s, _ = np.linalg.solve(M, a1 - a0)
        coins.append((a0 + s * u0, u0, u1, math.atan2(u0[0] * u1[1] - u0[1] * u1[0], u0 @ u1)))
    pts = []
    for i in range(n):
        c, u0, u1, ang = coins[i]
        cn, _, _, angn = coins[(i + 1) % n]
        t_in = RAYON_VIRAGE * math.tan(abs(ang) / 2)
        t_out = RAYON_VIRAGE * math.tan(abs(angn) / 2)
        # arc du coin i
        if abs(ang) > 1e-3:
            debut = c - u0 * t_in
            centre = debut + RAYON_VIRAGE * (np.array([-u0[1], u0[0]]) if ang < 0 else np.array([u0[1], -u0[0]])) * -1
            # centre : à gauche pour un virage à gauche, à droite pour un virage à droite
            gauche0 = np.array([u0[1], -u0[0]]) * -1                # normale à gauche de u0
            centre = debut + (gauche0 if ang > 0 else -gauche0) * RAYON_VIRAGE
            a_deb = math.atan2(*(debut - centre)[::-1])
            k = max(2, int(abs(ang) * RAYON_VIRAGE / 0.2))
            for j in range(k):
                a = a_deb + ang * j / k
                pts.append(centre + RAYON_VIRAGE * np.array([math.cos(a), math.sin(a)]))
            depart = c + u1 * t_in
        else:
            depart = c
        fin = cn - u1 * t_out
        L = np.linalg.norm(fin - depart)
        for j in range(int(L / 0.2)):
            pts.append(depart + u1 * (0.2 * j))
    pts = np.array(pts)
    seg = np.diff(np.vstack([pts, pts[:1]]), axis=0)
    caps = np.arctan2(seg[:, 1], seg[:, 0])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(seg, axis=1))])
    # courbure -> vitesse limite dans les virages
    dcap = np.abs((np.diff(np.concatenate([caps, caps[:1]])) + np.pi) % (2 * np.pi) - np.pi)
    virage = np.convolve(dcap > 1e-3, np.ones(60), mode="same") > 0
    stop = np.zeros(len(pts), bool)
    if STOP in lettres:                                         # point d'arrêt : 3 m avant le coin du carrefour central
        i = lettres.index(STOP)
        u0 = coins[i][1]
        c = np.array(NOEUDS[STOP], dtype=float) - u0 * 9.0 + VOIE * np.array([-u0[1], u0[0]])   # ligne de stop 9 m avant le centre du carrefour
        stop[int(np.argmin(np.linalg.norm(pts - c, axis=1)))] = True
    return pts, caps, s[:-1], s[-1], virage, stop


class Voiture:
    def __init__(self, nom, modele, lettres, v, s0):
        self.nom, self.modele, self.v_croisiere = nom, modele, v
        self.pts, self.caps, self.s_cum, self.L, self.virage, self.stop = circuit(lettres)
        self.s, self.v, self.t_arret, self.stop_fait, self.bloquee = s0 % self.L, 0.0, 0.0, None, 0.0

    def indice(self, s=None):
        return int(np.searchsorted(self.s_cum, (self.s if s is None else s) % self.L, side="right") - 1) % len(self.pts)

    def pos(self):
        i = self.indice(); return self.pts[i], self.caps[i]


R_ZONE = 8.0                # m : rayon d'un carrefour réservé (la ligne de stop, 9 m avant le centre, reste dehors)
DEMANDE = 18.0              # m : une voiture demande le carrefour à cette distance de son entrée
OCCUPANT = {}               # carrefour -> nom de la voiture qui l'occupe
DEMANDES = {}               # carrefour -> {nom : instant de la demande}
t_global = [0.0]
_NOEUDS_A = {k: np.array(x, dtype=float) for k, x in NOEUDS.items()}


def zone_de(p):
    for k, c in _NOEUDS_A.items():
        if float(np.linalg.norm(p - c)) < R_ZONE:
            return k
    return None


def carrefour(v, p, t):
    """Renvoie la distance d'obstacle imposée par les carrefours (REGARD si rien), et tient les réservations à jour."""
    ici = zone_de(p)
    # prochain carrefour sur ma route (hors celui où je suis) et distance à son entrée
    i0 = v.indice(); prochain, d_entree = None, None
    for j in range(0, int((DEMANDE + 2 * R_ZONE) / 0.2), 2):
        z = zone_de(v.pts[(i0 + j) % len(v.pts)])
        if z is not None and z != ici:
            prochain, d_entree = z, 0.2 * j
            break
    # libérer ce que je ne traverse plus
    for k in list(OCCUPANT):
        if OCCUPANT[k] == v.nom and k != ici and k != prochain:
            del OCCUPANT[k]
    for k in list(DEMANDES):
        if k != prochain:
            DEMANDES[k].pop(v.nom, None)
    if ici is not None:
        OCCUPANT.setdefault(ici, v.nom)
    if prochain is None or d_entree > DEMANDE:
        return REGARD
    dem = DEMANDES.setdefault(prochain, {})
    dem.setdefault(v.nom, t)
    occ = OCCUPANT.get(prochain)
    premier = min(dem.items(), key=lambda x: (x[1], x[0]))[0]
    if occ == v.nom or (occ is None and premier == v.nom):
        if d_entree < 6.0:
            OCCUPANT[prochain] = v.nom                      # j'entre : le carrefour est à moi
        return REGARD
    return max(d_entree - 1.5, 0.0) + 6.0                  # j'attends 1,5 m avant l'entrée du carrefour


def pas(voitures, dt):
    t_global[0] += dt
    etats = [v.pos() for v in voitures]
    n = int(REGARD / 0.2)
    futurs = []
    for v in voitures:                                         # route que chaque voiture va parcourir (REGARD m)
        i0 = v.indice()
        futurs.append(v.pts[[(i0 + j) % len(v.pts) for j in range(0, n, 3)]])
    for k, v in enumerate(voitures):
        p, cap = etats[k]
        u = np.array([math.cos(cap), math.sin(cap)])
        i0 = v.indice()
        cible_v = V_VIRAGE if v.virage[[(i0 + j) % len(v.pts) for j in range(0, 60, 5)]].any() else v.v_croisiere
        obstacle = REGARD
        for m, w in enumerate(voitures):
            if m == k:
                continue
            q, capq = etats[m]
            r = q - p
            le_long = float(r @ u)
            # 1) une voiture SUR ma route devant moi (même voie, ou déjà engagée dans le carrefour) : je garde mes distances
            uq = np.array([math.cos(capq), math.sin(capq)])
            d_route = np.min([np.linalg.norm(futurs[k] - (q + a_ * uq), axis=1) for a_ in (-1.8, 0.0, 1.8)], axis=0)   # avant, centre, arrière
            if le_long > 0 and d_route.min() < 2.6:
                obstacle = min(obstacle, 0.6 * int(np.argmin(d_route)) + 0.0 if False else float(3 * 0.2 * np.argmin(d_route)))
                continue
        # carrefours réservés : une seule voiture à la fois dans un carrefour (rayon R_ZONE), la première arrivée d'abord
        obstacle = min(obstacle, carrefour(v, p, t_global[0]))
        # arrêt au stop
        fenetre = [(i0 + j) % len(v.pts) for j in range(0, 40)]
        if v.stop[fenetre].any():
            if v.stop_fait is None:
                v.stop_fait = 0.0
            ds = 0.2 * next(j for j in range(40) if v.stop[(i0 + j) % len(v.pts)])
            if v.stop_fait < ARRET_STOP:
                obstacle = min(obstacle, ds + 6.0)
                if v.v < 0.05 and ds < 1.5:
                    v.stop_fait += dt
        else:
            v.stop_fait = None
        # vitesse voulue : pouvoir s'arrêter 6 m avant l'obstacle
        marge = obstacle - 6.0
        v_max_obst = math.sqrt(max(0.0, 2 * FREIN * marge)) if obstacle < REGARD else 99.0
        voulue = min(cible_v, v_max_obst)
        v.v = min(voulue, v.v + ACC * dt) if voulue > v.v else max(voulue, v.v - FREIN * 1.5 * dt)
        v.bloquee = v.bloquee + dt if v.v < 0.05 else 0.0
        v.s = (v.s + v.v * dt) % v.L


def rectangles_se_touchent(p1, c1, p2, c2, L=4.6, l=1.9):
    def coins(p, c):
        u = np.array([math.cos(c), math.sin(c)]); w = np.array([-u[1], u[0]])
        return [p + a * u * L / 2 + b * w * l / 2 for a in (-1, 1) for b in (-1, 1)]
    A, B = coins(p1, c1), coins(p2, c2)
    for c in (c1, c2):
        for ax in (np.array([math.cos(c), math.sin(c)]), np.array([-math.sin(c), math.cos(c)])):
            pa = [x @ ax for x in A]; pb = [x @ ax for x in B]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


def simulation(duree=900.0):
    """Test sans AirSim : 15 min de trafic, on cherche le moindre contact entre deux voitures."""
    voitures = [Voiture(*x) for x in VOITURES]
    for v in voitures:
        print(f"{v.nom:16s} circuit de {v.L:.0f} m")
    t, contacts, dmin, arrets_longs = 0.0, 0, 99.0, 0
    while t < duree:
        pas(voitures, CYCLE); t += CYCLE
        E = [v.pos() for v in voitures]
        for i in range(len(E)):
            for j in range(i + 1, len(E)):
                d = float(np.linalg.norm(E[i][0] - E[j][0])); dmin = min(dmin, d)
                if d < 6 and rectangles_se_touchent(E[i][0], E[i][1], E[j][0], E[j][1]):
                    contacts += 1
                    if contacts <= 5:
                        print(f"  CONTACT t={t:.1f}s {voitures[i].nom} / {voitures[j].nom} à N{E[i][0][0]:.0f} E{E[i][0][1]:.0f}")
        arrets_longs = max(arrets_longs, max(v.bloquee for v in voitures))
    print(f"{duree:.0f} s simulées : contacts {contacts}, distance min entre centres {dmin:.1f} m, plus long arrêt {arrets_longs:.1f} s")
    print("tours faits :", {v.nom: round((v.s) / v.L, 2) for v in voitures})


def main():
    a = argparse.ArgumentParser(); a.add_argument("--simulation", action="store_true"); a.add_argument("--duree", type=float, default=0.0)
    args = a.parse_args()
    if args.simulation:
        simulation(); return
    import airsim
    if os.path.exists(FICHIER_ARRET):
        os.replace(FICHIER_ARRET, os.path.join("_a_ranger", FICHIER_ARRET))   # reste d'une série précédente
    c = airsim.MultirotorClient(); c.confirmConnection()
    voitures = [Voiture(*x) for x in VOITURES]
    crees = []
    try:
        for v in voitures:
            p, cap = v.pos()
            cap_m = float(cap) + math.radians(DECALAGE_CAP.get(v.modele, 0.0))
            nom = c.simSpawnObject(v.nom, v.modele, airsim.Pose(airsim.Vector3r(float(p[0]), float(p[1]), Z_SOL),
                                                                airsim.to_quaternion(0, 0, cap_m)), airsim.Vector3r(1, 1, 1), False)
            if not nom:
                raise SystemExit(f"Création impossible : {v.nom} ({v.modele})")
            if v.nom in COULEURS:                               # peinture unie
                import cv2
                os.makedirs("couleurs", exist_ok=True)
                f = os.path.abspath(os.path.join("couleurs", v.nom + ".png"))
                cv2.imwrite(f, np.full((64, 64, 3), COULEURS[v.nom], np.uint8))
                c.simSetObjectMaterialFromTexture(nom, f)
            crees.append(nom)
        print(f"{len(crees)} voitures créées ; trafic en boucle (Ctrl+C pour arrêter).", flush=True)
        with open("cible_verite.csv", "w", newline="") as fc, open("trafic_verite.csv", "w", newline="") as ft:
            wc, wt = csv.writer(fc), csv.writer(ft)
            wc.writerow(["temps_s", "nord_m", "est_m", "z_m", "vitesse_m_s", "cap_deg"])
            wt.writerow(["temps_s", "nom", "nord_m", "est_m", "vitesse_m_s", "cap_deg"])
            debut = time.time(); dernier = -10.0
            while args.duree <= 0 or time.time() - debut < args.duree:
                t0 = time.time()
                if os.path.exists(FICHIER_ARRET):
                    print("Arrêt demandé (stop_trafic.txt).", flush=True)
                    break
                pas(voitures, CYCLE)
                for v, nom in zip(voitures, crees):
                    p, cap = v.pos()
                    cap_m = float(cap) + math.radians(DECALAGE_CAP.get(v.modele, 0.0))
                    c.simSetObjectPose(nom, airsim.Pose(airsim.Vector3r(float(p[0]), float(p[1]), Z_SOL),
                                                        airsim.to_quaternion(0, 0, cap_m)), True)
                    ligne = [f"{t0:.3f}", f"{p[0]:.2f}", f"{p[1]:.2f}", f"{v.v:.2f}", f"{math.degrees(cap) % 360:.1f}"]
                    wt.writerow(ligne[:1] + [v.nom] + ligne[1:])
                    if v.nom == "cible_sky_track":
                        wc.writerow(ligne[:3] + [f"{Z_SOL:.2f}"] + ligne[3:])
                fc.flush(); ft.flush()
                if t0 - debut - dernier >= 10:
                    dernier = t0 - debut
                    print(f"  {dernier:5.0f} s : " + " | ".join(f"{v.nom[:9]} {v.v:3.1f} m/s" for v in voitures), flush=True)
                time.sleep(max(0.0, CYCLE - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        for nom in crees:
            c.simDestroyObject(nom)
        print("Voitures supprimées.", flush=True)


if __name__ == "__main__":
    main()
