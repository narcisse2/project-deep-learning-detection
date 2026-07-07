import cv2
import numpy as np

# Afficher la version d'OpenCV
print(cv2.__version__)

# Charger l'image
chemin_image = r"C:\Users\thuyt\anaconda3\conda-meta\Human_faces.jpg"
visages = cv2.imread(chemin_image)
gray = cv2.cvtColor(visages, cv2.COLOR_BGR2GRAY)

# Charger le classificateur en cascade pour les yeux
cascade_yeux_path = r"C:\Users\thuyt\anaconda3\conda-meta\haarcascade_eye.xml"
eye_cascade = cv2.CascadeClassifier(cascade_yeux_path)

# Fonction pour détecter les yeux et dessiner un carré autour
def detecterYeux(cheminDeLimage):
    visages = cv2.imread(cheminDeLimage)
    gray = cv2.cvtColor(visages, cv2.COLOR_BGR2GRAY)

    # Détecter les yeux dans l'image
    eyes = eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=10, minSize=(10, 10))

    # Dessiner des carrés autour des yeux détectés
    for (x, y, w, h) in eyes:
        cv2.rectangle(visages, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Couleur verte

    # Afficher le résultat
    cv2.imshow('Yeux détectés', visages)

    # Attendre une touche pour fermer la fenêtre
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Appeler la fonction pour détecter les yeux
detecterYeux(chemin_image)