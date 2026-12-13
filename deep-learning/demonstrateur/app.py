"""Démonstrateur : API de vérification des preuves photographiques de livraison, et sa page web.

Lancement (depuis le dossier deep-learning, après extraction du modèle, voir modele/README.md) :
    uvicorn demonstrateur.app:app --host 127.0.0.1 --port 8000

Routes :
    GET  /          la page web (demonstrateur/static/index.html)
    GET  /sante     état du service : modèle chargé, version, seuil
    POST /verifier  reçoit une photo (champ « photo ») et le cadrage (« centre », « bas », …),
                    renvoie la probabilité OK, la décision et l'image carrée analysée

Le modèle est celui du notebook parcel_check_ai (ConvNeXt-Tiny, images 384 × 384), et le seuil
celui réglé par validation croisée. Le prétraitement reproduit le chemin d'une image du dataset :
rotation EXIF, carré pris à la position choisie, réduction en 384, enregistrement JPEG de qualité 95,
puis lecture par TensorFlow comme dans le notebook.
"""
import base64
import csv
import datetime
import hashlib
import io
import json
import os
import time

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

import keras
import tensorflow as tf

# --- Emplacements -------------------------------------------------------------------------------
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ICI = os.path.dirname(os.path.abspath(__file__))
CHEMIN_MODELE = os.path.join(RACINE, "modele/modele_final.keras")      # extrait de l'archive modele_final.7z.*
REGLAGES = os.path.join(RACINE, "modele/modele_final.json")            # réseau, taille et seuil enregistrés par le notebook
JOURNAL = os.path.join(ICI, "journal/predictions.csv")                               # non versionné

# --- Paramètres, repris du notebook --------------------------------------------------------------
reglages = json.load(open(REGLAGES))
TAILLE = reglages["taille"]                        # taille d'entrée du modèle (384)
SEUIL = reglages["seuil"]                          # seuil réglé par validation croisée (0,322)
RESEAU = reglages["reseau"]
# position du carré dans l'image (horizontale, verticale), comme pour le dataset
POSITIONS = {"centre": (0.5, 0.5), "haut": (0.5, 0.0), "bas": (0.5, 1.0), "gauche": (0.0, 0.5), "droite": (1.0, 0.5)}
TAILLE_MAX = 20 * 1024 * 1024                      # photo de 20 Mo au plus

# --- Chargement du modèle, une seule fois au démarrage -------------------------------------------------
modele = keras.saving.load_model(CHEMIN_MODELE)
empreinte = hashlib.sha256(open(CHEMIN_MODELE, "rb").read()).hexdigest()[:12]   # identifie le fichier du modèle
VERSION = f"{RESEAU} {TAILLE} px, notebook parcel_check_ai, modèle {empreinte}"
modele.predict(np.zeros((1, TAILLE, TAILLE, 3), "float32"), verbose=0)          # premier calcul (préchauffage)

app = FastAPI(
    title="Démonstrateur : preuves photographiques de livraison",
    description="Vérifie qu'une photo prise par un livreur prouve bien la livraison : un colis est visible "
                "dans une boîte aux lettres ou devant une porte / un portail. ParcelCheckAI, modèle du notebook parcel_check_ai.",
    version="1.0")


def preparer(contenu, cadrage):
    """Photo reçue → JPEG carré 384 × 384, exactement comme le dataset a été préparé."""
    im = Image.open(io.BytesIO(contenu))
    im.draft("RGB", (TAILLE * 2, TAILLE * 2))      # décodage JPEG accéléré, comme pour le dataset
    im = ImageOps.exif_transpose(im)               # photo de téléphone : remettre à l'endroit
    im = im.convert("RGB")
    carre = ImageOps.fit(im, (TAILLE, TAILLE), Image.Resampling.LANCZOS, centering=POSITIONS[cadrage])
    tampon = io.BytesIO()
    carre.save(tampon, "JPEG", quality=95, subsampling=0)   # mêmes réglages que les images du dataset
    return tampon.getvalue()


def lire_comme_le_notebook(jpeg):
    """JPEG → tableau de pixels, avec les fonctions TensorFlow du notebook (fonction « lire »).
    Pillow et TensorFlow ne décodent pas un JPEG exactement de la même façon : quelques niveaux d'écart
    sur certains pixels, qui suffisent à déplacer une probabilité proche du seuil."""
    image = tf.io.decode_jpeg(jpeg, channels=3)
    image = tf.image.resize(image, (TAILLE, TAILLE))
    return image.numpy()[None]                     # 1 × 384 × 384 × 3, pixels de 0 à 255


def nom_sur(nom):
    """Nom de fichier pour le journal : sans chemin, et neutralisé s'il commence comme une formule de
    tableur (=, +, -, @), pour qu'ouvrir le journal dans un tableur n'exécute rien."""
    nom = os.path.basename((nom or "").replace("\\", "/"))[:200]
    return "'" + nom if nom[:1] in ("=", "+", "-", "@", "\t", "\r") else nom


def journaliser(ligne):
    """Une ligne par vérification : sert à surveiller le service (pas d'image conservée)."""
    os.makedirs(os.path.dirname(JOURNAL), exist_ok=True)
    nouveau = not os.path.exists(JOURNAL)
    with open(JOURNAL, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ligne))
        if nouveau:
            w.writeheader()
        w.writerow(ligne)


@app.get("/", summary="Page web du démonstrateur")
def page():
    """Affiche la page web qui permet de choisir une photo, de l'envoyer à l'API et de lire le résultat."""
    return FileResponse(os.path.join(ICI, "static/index.html"))


@app.get("/sante", summary="État du service")
def sante():
    """Indique si le service est prêt, et donne la version du modèle chargé, le seuil de décision, la taille
    des images analysées et les cadrages acceptés."""
    return {"statut": "ok", "modele": VERSION, "seuil": SEUIL, "taille": TAILLE, "cadrages": list(POSITIONS)}


@app.post("/verifier", summary="Vérifier une photo de livraison")
def verifier(photo: UploadFile = File(..., description="photo à vérifier (JPEG, PNG… 20 Mo au plus)"),
             cadrage: str = Form("centre", description="partie de la photo à analyser : centre, bas, haut, gauche ou droite")):
    """Vérifie si la photo soumise contient un colis dans une boîte aux lettres ou un colis devant une porte /
    un portail. Renvoie la probabilité qu'un colis soit visible, la décision (OK : la photo peut servir de
    preuve ; KO : la photo est à reprendre), le seuil utilisé et l'image carrée réellement analysée."""
    debut = time.perf_counter()
    if cadrage not in POSITIONS:
        raise HTTPException(400, f"cadrage inconnu : {cadrage} (attendus : {', '.join(POSITIONS)})")
    contenu = photo.file.read(TAILLE_MAX + 1)
    if len(contenu) > TAILLE_MAX:
        raise HTTPException(413, "photo trop lourde (20 Mo au plus)")
    try:
        jpeg = preparer(contenu, cadrage)
    except Exception:
        raise HTTPException(400, "fichier illisible : ce n'est pas une image")

    probabilite = float(modele.predict(lire_comme_le_notebook(jpeg), verbose=0)[0, 0])
    decision = "OK" if probabilite >= SEUIL else "KO"
    duree_ms = round((time.perf_counter() - debut) * 1000)

    journaliser({"date": datetime.datetime.now().isoformat(timespec="seconds"), "fichier": nom_sur(photo.filename),
                 "cadrage": cadrage, "probabilite_OK": round(probabilite, 4), "decision": decision,
                 "seuil": SEUIL, "duree_ms": duree_ms, "modele": VERSION})
    return {"probabilite_OK": round(probabilite, 4), "decision": decision, "seuil": SEUIL,
            "cadrage": cadrage, "duree_ms": duree_ms, "modele": VERSION,
            "image_analysee": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}   # ce que le modèle a vu
