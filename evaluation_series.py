# evaluation_series.py : métriques de la phase 5 du cahier des charges, pour une ou plusieurs séries d'essais.
#
#   python evaluation_series.py temoin_gris v14_temoin v14_bas12 ...     (noms des dossiers logs\<série>)
#
# Pour chaque essai (logs\<série>\essai_<voiture>.log -> pilote_vols\pilote_...\journal.csv) et la vérité terrain
# (logs\<série>\trafic_verite.csv), sur la fenêtre de l'essai (essai.txt : début et durée) :
#   champ %     : part du temps où la VRAIE voiture est dans le champ de la caméra de suivi (géométrie : FOV 90° x 73,7°,
#                 inclinée de 25° ; lacet du drone déduit du journal ; tangage et feuillages ignorés)
#   bonne %     : part du temps où la cible estimée est à moins de 5 m de la vraie voiture, vue ou prévue, hors PERDUE
#                 (même définition que « bonne voiture » de bilan_essais.py)
#   vue+juste % : plus strict : la cible est VUE à l'image et estimée à moins de 5 m
#   distance    : distance 3D drone - vraie voiture (moyenne, et écart-type), pendant que la cible est suivie
#   collisions  : messages « COLLISION avec » du pilote
#   jerk        : dérivée de l'accélération du drone (positions du journal ré-échantillonnées à 10 Hz, Savitzky-Golay
#                 fenêtre 1,5 s, degré 3) : moyenne quadratique et 95e centile (m/s³)
#   feuillage % : part du temps où plus de 5 % de l'image de profondeur de suivi est à moins de 3 m (journaux v14)
# Scénarios (d'après la vérité terrain de la voiture suivie) : virage (lacet > 10 °/s), changement de vitesse
# (|accélération| > 1 m/s²), ligne droite (le reste), et sous les arbres (feuillage, v14).
# Sortie : un tableau par essai, un tableau par série et par scénario, et evaluation_<séries>.csv.
import csv
import math
import os
import re
import sys

import numpy as np

FOV_H, LARGEUR, HAUTEUR_IMG, INCLINAISON = 90.0, 640, 480, 25.0
HAUTEUR_VOITURE = 0.7
SEUIL_BON, SEUIL_FEUILLAGE_PART = 5.0, 0.05


def savgol_derivee(y, fenetre, degre, deriv, dt):
    """Savitzky-Golay sans scipy (le PC n'en a pas forcément) : coefficients par moindres carrés."""
    m = fenetre // 2
    x = np.arange(-m, m + 1, dtype=float)
    A = np.vander(x, degre + 1, increasing=True)
    c = np.linalg.pinv(A)[deriv] * math.factorial(deriv) / dt ** deriv
    yp = np.pad(y, m, mode="edge")
    return np.convolve(yp, c[::-1], mode="valid")


def dans_le_champ(dn, de, h, lacet):
    """Vrai si un point à (dn, de) m (nord, est) du drone et h m plus bas est dans l'image de la caméra de suivi."""
    az = math.atan2(de, dn) - lacet
    D = math.hypot(dn, de)
    f, r = D * math.cos(az), D * math.sin(az)
    p = math.radians(INCLINAISON)
    xc = f * math.cos(p) + h * math.sin(p)
    zc = -f * math.sin(p) + h * math.cos(p)
    if xc <= 0.5:
        return False
    th = math.tan(math.radians(FOV_H / 2))
    return abs(r / xc) <= th and abs(zc / xc) <= th * HAUTEUR_IMG / LARGEUR


def lire_verite(chemin):
    v = {}
    for r in csv.DictReader(open(chemin, newline="", encoding="utf-8")):
        v.setdefault(r["nom"], []).append((float(r["temps_s"]), float(r["nord_m"]), float(r["est_m"]), float(r["vitesse_m_s"]), float(r["cap_deg"])))
    return {k: np.array(sorted(x)) for k, x in v.items()}


def etat_voiture(tr, t):
    """Position, et scénario (virage / vitesse / droite) de la voiture à l'instant t (vérité terrain)."""
    n = np.interp(t, tr[:, 0], tr[:, 1])
    e = np.interp(t, tr[:, 0], tr[:, 2])
    t1, t2 = t - 0.5, t + 0.5
    v1, v2 = np.interp([t1, t2], tr[:, 0], tr[:, 3])
    c = np.unwrap(np.radians(tr[:, 4]))
    c1, c2 = np.interp([t1, t2], tr[:, 0], c)
    if abs(math.degrees(c2 - c1)) > 10.0:
        sc = "virage"
    elif abs(v2 - v1) > 1.0:
        sc = "vitesse"
    else:
        sc = "droite"
    return n, e, sc


def evaluer_essai(log, racine, verite):
    texte = open(log, encoding="utf-8", errors="replace").read()
    m = re.search(r"Enregistrement des suivis \(journal \+ images\) : (pilote_vols.pilote_\d{8}_\d{6})", texte)
    if not m:
        return None
    dossier = os.path.join(racine, m.group(1).replace("\\", os.sep))
    if not os.path.exists(os.path.join(dossier, "essai.txt")):
        return None
    nom, t_essai, duree, _ = open(os.path.join(dossier, "essai.txt")).read().strip().split(";")
    t_essai, duree = float(t_essai), float(duree)
    lignes = [r for r in csv.DictReader(open(os.path.join(dossier, "journal.csv"), newline="", encoding="utf-8"))
              if t_essai <= float(r["temps_s"]) <= t_essai + duree]
    tr = verite[nom]
    res = {"voiture": nom, "duree": duree, "collisions": texte.count("COLLISION avec"),
           "faux_fixes": texte.count("[v14] cible")}
    tps, champ, bon, vj, dist, feuil, scen = [], [], [], [], [], [], []
    pos = []
    for i, r in enumerate(lignes):
        t = float(r["temps_s"])
        dt = (float(lignes[i + 1]["temps_s"]) - t) if i + 1 < len(lignes) else 0.1
        dt = min(dt, 1.0)
        n, e, sc = etat_voiture(tr, t)
        dn_, de_ = float(r["drone_nord"]), float(r["drone_est"])
        h = float(r["hauteur_m"])
        cn, ce = float(r["cible_nord"]), float(r["cible_est"])
        lacet = math.atan2(ce - de_, cn - dn_) - math.radians(float(r["erreur_lacet_deg"]))
        champ.append(dans_le_champ(n - dn_, e - de_, h - HAUTEUR_VOITURE, lacet))
        juste = r["phase"] != "PERDUE" and math.hypot(cn - n, ce - e) < SEUIL_BON
        bon.append(juste)
        vj.append(juste and int(r["vue"]) == 1)
        dist.append(math.sqrt((n - dn_) ** 2 + (e - de_) ** 2 + (h - HAUTEUR_VOITURE) ** 2))
        f = float(r["feuillage"]) if "feuillage" in r and r["feuillage"] not in ("", "nan") else float("nan")
        feuil.append(f)
        scen.append(sc)
        tps.append(dt)
        pos.append((t, dn_, de_, -h))
    tps = np.array(tps)
    fin = (float(lignes[-1]["temps_s"]) - t_essai) if lignes else 0.0
    manque = max(0.0, duree - fin)                     # après « relâchée » : plus de journal, ni champ ni suivi
    tot = tps.sum() + manque
    champ, bon, vj, dist, feuil = np.array(champ), np.array(bon), np.array(vj), np.array(dist), np.array(feuil)
    res.update(champ=100 * tps[champ].sum() / tot, bonne=100 * tps[bon].sum() / tot, vue_juste=100 * tps[vj].sum() / tot,
               dist_moy=float(np.average(dist[bon], weights=tps[bon])) if bon.any() else float("nan"),
               dist_et=float(np.sqrt(np.cov(dist[bon], aweights=tps[bon]))) if bon.sum() > 2 else float("nan"))
    if np.isfinite(feuil).any():
        ok = np.isfinite(feuil)
        res["feuillage"] = 100 * tps[ok & (feuil > SEUIL_FEUILLAGE_PART)].sum() / tps[ok].sum()
    else:
        res["feuillage"] = float("nan")
    # jerk
    P = np.array(pos)
    if len(P) > 30:
        tg = np.arange(P[0, 0], P[-1, 0], 0.1)
        J = np.stack([savgol_derivee(np.interp(tg, P[:, 0], P[:, k]), 15, 3, 3, 0.1) for k in (1, 2, 3)], axis=1)
        jn = np.linalg.norm(J, axis=1)[7:-7]
        res["jerk_rms"], res["jerk_p95"] = float(np.sqrt(np.mean(jn ** 2))), float(np.percentile(jn, 95))
    else:
        res["jerk_rms"] = res["jerk_p95"] = float("nan")
    # par scénario : (temps, temps dans le champ, temps bonne voiture)
    par = {}
    for s_, dt_, c_, b_, f_ in zip(scen, tps, champ, bon, feuil):
        for cle in (s_, "sous arbres") if (np.isfinite(f_) and f_ > SEUIL_FEUILLAGE_PART) else (s_,):
            a = par.setdefault(cle, [0.0, 0.0, 0.0])
            a[0] += dt_
            a[1] += dt_ * c_
            a[2] += dt_ * b_
    res["scenarios"] = par
    return res


def main():
    racine = os.path.dirname(os.path.abspath(__file__))
    series = sys.argv[1:] or ["temoin_gris"]
    lignes_csv = []
    for s in series:
        d = os.path.join(racine, "logs", s)
        verite = lire_verite(os.path.join(d, "trafic_verite.csv"))
        res = [r for r in (evaluer_essai(os.path.join(d, f), racine, verite) for f in sorted(os.listdir(d))
                           if f.startswith("essai_") and f.endswith(".log")) if r]
        print(f"\n=== série {s} : {len(res)} essais ===")
        print(f"{'voiture':16s} {'champ %':>8s} {'bonne %':>8s} {'vue+j %':>8s} {'dist m':>7s} {'±':>5s} {'collis.':>7s} {'jerk rms':>9s} {'jerk p95':>9s} {'feuill. %':>9s} {'faux fixes':>10s}")
        for r in res:
            print(f"{r['voiture']:16s} {r['champ']:8.0f} {r['bonne']:8.0f} {r['vue_juste']:8.0f} {r['dist_moy']:7.1f} {r['dist_et']:5.1f} {r['collisions']:7d} "
                  f"{r['jerk_rms']:9.2f} {r['jerk_p95']:9.2f} {r['feuillage']:9.1f} {r['faux_fixes']:10d}")
            lignes_csv.append({"serie": s, **{k: v for k, v in r.items() if k != "scenarios"}})
        if not res:
            continue
        T = sum(r["duree"] for r in res)
        moy = lambda k: sum(r[k] * r["duree"] for r in res if np.isfinite(r[k])) / sum(r["duree"] for r in res if np.isfinite(r[k])) if any(np.isfinite(r[k]) for r in res) else float("nan")
        print(f"{'TOUS':16s} {moy('champ'):8.0f} {moy('bonne'):8.0f} {moy('vue_juste'):8.0f} {moy('dist_moy'):7.1f} {'':5s} {sum(r['collisions'] for r in res):7d} "
              f"{moy('jerk_rms'):9.2f} {moy('jerk_p95'):9.2f} {moy('feuillage'):9.1f} {sum(r['faux_fixes'] for r in res):10d}   ({T:.0f} s)")
        tot = {}
        for r in res:
            for k, (a, b, c) in r["scenarios"].items():
                x = tot.setdefault(k, [0.0, 0.0, 0.0])
                x[0] += a; x[1] += b; x[2] += c
        print(f"  par scénario : " + " | ".join(f"{k} {v[0]:.0f} s : champ {100 * v[1] / v[0]:.0f} %, bonne {100 * v[2] / v[0]:.0f} %"
                                               for k, v in sorted(tot.items()) if v[0] > 0))
        for k, v in tot.items():
            lignes_csv.append({"serie": s, "voiture": "scenario:" + k, "duree": v[0], "champ": 100 * v[1] / v[0] if v[0] else float("nan"),
                               "bonne": 100 * v[2] / v[0] if v[0] else float("nan")})
    sortie = os.path.join(racine, "logs", "evaluation_" + "_".join(series) + ".csv")
    cles = ["serie", "voiture", "duree", "champ", "bonne", "vue_juste", "dist_moy", "dist_et", "collisions", "jerk_rms", "jerk_p95", "feuillage", "faux_fixes"]
    with open(sortie, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cles, extrasaction="ignore")
        w.writeheader()
        for l in lignes_csv:
            w.writerow(l)
    print(f"\n-> {sortie}")


if __name__ == "__main__":
    main()
