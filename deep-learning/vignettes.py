"""Affichage des photos du dataset dans le notebook.

- sous chaque vignette, la source et la licence de la photo (`legende`) ;
- après chaque figure, les crédits complets : auteur, licence, lien (`credits`), exigés par les licences CC BY et CC BY-SA ;
- les numéros de maison lisibles, listés dans `floutage.csv`, sont floutés (`flouter`).
"""
import csv
import os

import numpy as np
from PIL import Image, ImageFilter

ICI = os.path.dirname(os.path.abspath(__file__))
CREDITS = {r["fichier"]: r for r in csv.DictReader(open(os.path.join(ICI, "donnees", "credits.csv")))}
ZONES = {}
for r in csv.DictReader(open(os.path.join(ICI, "floutage.csv"))):
    ZONES.setdefault(r["fichier"], []).append(tuple(float(r[k]) for k in ("x0", "y0", "x1", "y1")))


def legende(nom):
    """Texte court sous une vignette : la source, puis la licence."""
    c = CREDITS[nom]
    return f"{c['source']}\n{c['licence']}"


def flouter(image, nom):
    """Floute les zones de `floutage.csv` pour cette photo. Les zones sont en fractions de la largeur et de la hauteur."""
    im = Image.fromarray(np.clip(np.asarray(image), 0, 255).astype("uint8"))
    for x0, y0, x1, y1 in ZONES.get(nom, []):
        boite = (int(x0 * im.width), int(y0 * im.height), int(x1 * im.width), int(y1 * im.height))
        rayon = max(3, (boite[2] - boite[0]) // 4)
        im.paste(im.crop(boite).filter(ImageFilter.GaussianBlur(rayon)), boite)
    return np.asarray(im)


def credits(noms):
    """Affiche les crédits des photos montrées : auteur, licence et lien."""
    print("Crédits des photos ci-dessus :")
    for nom in dict.fromkeys(noms):                     # sans doublon, dans l'ordre d'affichage
        c = CREDITS[nom]
        lien = f" — {c['lien']}" if c["lien"] else ""
        print(f"  • {nom} : {c['auteur']}, {c['licence']}{lien}")
