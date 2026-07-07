import torch
import cv2
import numpy as np

# Charger le modèle YOLOv5 pré-entraîné (assurez-vous d'avoir un modèle adapté à la détection des articulations)
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')  # Peut nécessiter un modèle personnalisé

# Ouvrir la vidéo
video_path = r"C:\Users\thuyt\Documents\tp opencv\foot.mp4"
cap = cv2.VideoCapture(video_path)

# Vérifier si la vidéo s'ouvre correctement
if not cap.isOpened():
    print("Impossible d'ouvrir la vidéo")
else:
    # Création d'une fenêtre redimensionnable
    cv2.namedWindow("Suivi des épaules et genoux", cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Fin de la vidéo ou erreur de lecture.")
            break

        # Convertir en RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Détection des objets
        results = model(rgb_frame)
        detections = results.pandas().xyxy[0]
        
        # Suivi des parties du corps
        for _, row in detections.iterrows():
            label = row['name']
            confidence = row['confidence']
            if label == 'person' and confidence > 0.5:
                startX, startY = int(row['xmin']), int(row['ymin'])
                endX, endY = int(row['xmax']), int(row['ymax'])
                
                # Détection approximative des épaules et genoux (ajustement proportionnel)
                shoulder_y = int(startY + (endY - startY) * 0.25)
                knee_y = int(startY + (endY - startY) * 0.75)
                shoulder_x_left = startX + (endX - startX) * 0.25
                shoulder_x_right = startX + (endX - startX) * 0.75
                knee_x_left = startX + (endX - startX) * 0.25
                knee_x_right = startX + (endX - startX) * 0.75
                
                # Dessiner les points des épaules et genoux
                cv2.circle(frame, (int(shoulder_x_left), shoulder_y), 5, (0, 0, 255), -1)  # Rouge
                cv2.circle(frame, (int(shoulder_x_right), shoulder_y), 5, (0, 0, 255), -1)
                cv2.circle(frame, (int(knee_x_left), knee_y), 5, (255, 0, 0), -1)  # Bleu
                cv2.circle(frame, (int(knee_x_right), knee_y), 5, (255, 0, 0), -1)
                
                # Dessiner la boîte englobante
                cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
                text = f"Person: {confidence * 100:.2f}%"
                cv2.putText(frame, text, (startX, startY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Afficher la vidéo sans zoom
        cv2.imshow("Suivi des épaules et genoux", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
