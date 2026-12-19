# reglages_graphiques.py : change la qualité graphique de CityEnviron pendant qu'il tourne (commandes console Unreal).
# Utilisation : python reglages_graphiques.py leger     (ombres, effets, végétation, distance de vue au minimum)
#               python reglages_graphiques.py normal    (qualité « élevée », proche du réglage d'origine)
import sys
import airsim
NIVEAUX = {"leger": 0, "moyen": 1, "normal": 3}
n = NIVEAUX[sys.argv[1] if len(sys.argv) > 1 else "leger"]
c = airsim.MultirotorClient(); c.confirmConnection()
for cmd in ["sg.ShadowQuality", "sg.PostProcessQuality", "sg.EffectsQuality", "sg.FoliageQuality", "sg.ViewDistanceQuality", "sg.AntiAliasingQuality"]:
    print(cmd, n, "->", c.simRunConsoleCommand(f"{cmd} {n}"), flush=True)
