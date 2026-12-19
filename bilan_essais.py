# ============================================================
# bilan_essais.py : bilan des essais automatiques (pilote_interactif.py --essai NOM) faits depuis logs/debut_serie.txt.
# Pour chaque essai : on compare la position de la cible ESTIMÉE par le drone (caméra seule) à la VRAIE position de la
# voiture demandée (trafic_verite.csv, écrit par trafic_boucle.py). Python pur (pas de numpy) : marche partout.
# ============================================================
import bisect, csv, glob, math, os, sys

def lire_verite(fichier="trafic_verite.csv"):
    v = {}
    with open(fichier, newline="") as f:
        for r in csv.DictReader(f):
            v.setdefault(r["nom"], []).append((float(r["temps_s"]), float(r["nord_m"]), float(r["est_m"])))
    return v

def a_l_instant(liste, ts, t):
    i = bisect.bisect_left(ts, t)
    i = min(max(i, 0), len(liste) - 1)
    return liste[i] if abs(liste[i][0] - t) < 0.5 else None

def quantile(x, q):
    if not x:
        return float("nan")
    x = sorted(x); return x[min(len(x) - 1, int(q * len(x)))]

def bilan_essai(dossier, verite, tss):
    nom, t_essai, duree, pid = open(os.path.join(dossier, "essai.txt"), encoding="utf-8").read().strip().split(";")
    t_essai, duree = float(t_essai), float(duree)
    if nom not in verite:
        return None
    lignes = [r for r in csv.DictReader(open(os.path.join(dossier, "journal.csv"), newline="", encoding="utf-8"))
              if t_essai <= float(r["temps_s"]) <= t_essai + duree]
    err_vue, d_drone = [], []
    t_bon = t_faux = t_perdu = 0.0          # bonne voiture (< 5 m) / « vue » mais à plus de 8 m (autre objet) / perdue
    episodes, debut_faux = [], None
    for k, r in enumerate(lignes):
        t = float(r["temps_s"])
        t_suiv = float(lignes[k + 1]["temps_s"]) if k + 1 < len(lignes) else t
        dt = min(max(t_suiv - t, 0.0), 0.5)
        p = a_l_instant(verite[nom], tss[nom], t)
        try:
            cn, ce = float(r["cible_nord"]), float(r["cible_est"])
        except ValueError:
            cn = ce = float("nan")
        if p is None or math.isnan(cn) or r["phase"] == "PERDUE":
            t_perdu += dt
            continue
        e = math.hypot(cn - p[1], ce - p[2])
        d_drone.append(math.hypot(float(r["drone_nord"]) - p[1], float(r["drone_est"]) - p[2]))
        vue = r["vue"] == "1"
        if vue:
            err_vue.append(e)
        if e < 5.0:
            t_bon += dt
        if vue and e > 8.0:
            t_faux += dt
            if debut_faux is None:
                debut_faux = t
        elif debut_faux is not None and e <= 8.0:
            episodes.append((debut_faux - t_essai, t - debut_faux)); debut_faux = None
    if debut_faux is not None:
        episodes.append((debut_faux - t_essai, float(lignes[-1]["temps_s"]) - debut_faux))
    fin_journal = (float(lignes[-1]["temps_s"]) - t_essai) if lignes else 0.0
    t_perdu += max(0.0, duree - fin_journal)                  # après « relâchée », plus de journal : temps perdu
    return {"nom": nom, "dossier": os.path.basename(dossier), "duree": duree, "img_s": len(lignes) / fin_journal if fin_journal > 0 else 0.0,
            "err_med": quantile(err_vue, 0.5), "err_p90": quantile(err_vue, 0.9),
            "pct_bon": 100.0 * t_bon / duree, "t_faux": t_faux, "t_perdu": t_perdu, "episodes": episodes,
            "d_drone_med": quantile(d_drone, 0.5)}

def main():
    depuis = float(open(os.path.join("logs", "debut_serie.txt")).read()) if os.path.exists(os.path.join("logs", "debut_serie.txt")) else 0.0
    if len(sys.argv) > 1:
        depuis = float(sys.argv[1])
    verite = lire_verite()
    tss = {k: [x[0] for x in v] for k, v in verite.items()}
    res = []
    for d in sorted(glob.glob(os.path.join("pilote_vols", "pilote_*"))):
        f = os.path.join(d, "essai.txt")
        if os.path.exists(f) and float(open(f, encoding="utf-8").read().split(";")[1]) >= depuis:
            b = bilan_essai(d, verite, tss)
            if b:
                res.append(b)
    if not res:
        print("Aucun essai trouvé."); return
    print("BILAN DES ESSAIS : position de la cible estimée par le drone (caméra seule) comparée à la vraie position de la voiture\n")
    print(f"{'voiture':16s} {'durée':>6s} {'img/s':>6s} {'err méd':>8s} {'err p90':>8s} {'bonne voiture':>14s} {'mauvaise cible':>15s} {'perdue':>8s}")
    for b in res:
        print(f"{b['nom']:16s} {b['duree']:5.0f}s {b['img_s']:6.1f} {b['err_med']:7.1f}m {b['err_p90']:7.1f}m {b['pct_bon']:13.0f}% "
              f"{b['t_faux']:9.1f} s ({len(b['episodes'])}x) {b['t_perdu']:7.1f}s")
    for b in res:
        for (t, d) in b["episodes"]:
            print(f"  {b['nom']} : à t = {t:.0f} s, le drone croit voir sa cible mais suit autre chose (> 8 m) pendant {d:.1f} s  ({b['dossier']})")
    tot = sum(b["duree"] for b in res)
    print(f"\nTOTAL : {len(res)} essais, {tot:.0f} s ; bonne voiture {100 * sum(b['pct_bon'] * b['duree'] for b in res) / 100 / tot:.0f} % du temps, "
          f"mauvaise cible {sum(b['t_faux'] for b in res):.1f} s, perdue {sum(b['t_perdu'] for b in res):.1f} s.")
    print("(err méd / p90 : écart entre position estimée et vraie quand le drone voit sa cible ; bonne voiture : écart < 5 m)")

if __name__ == "__main__":
    main()
