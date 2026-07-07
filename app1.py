import numpy as np
import cv2

# Load the image
image = cv2.imread(r"C:\Users\thuyt\Documents\tp opencv\ordi.png")
if image is None:
    print("Erreur : Image non trouvée. Vérifiez le chemin.")
    exit()
(h, w) = image.shape[:2]

# Display the original image
cv2.imshow("Original Image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Load class labels
# Make sure you have the correct text file with class labels
with open(r"C:\Users\thuyt\Documents\tp opencv\synset_words.txt", 'r', encoding='ISO-8859-1') as f:
    classes = [line.strip().split(' ', 1)[1] for line in f]

# Load the pre-trained model
net = cv2.dnn.readNetFromCaffe(
    r"C:\Users\thuyt\Documents\tp opencv\deploy.prototxt",
    r"C:\Users\thuyt\Documents\tp opencv\bvlc_googlenet.caffemodel"
)

# Preprocess the image: create a blob and set the input
blob = cv2.dnn.blobFromImage(image, 1.0, (224, 224), (104, 117, 123))
net.setInput(blob)
outp = net.forward()

# Get the top 5 predictions
idx = np.argsort(outp[0])[::-1][:5]

# Loop through the top predictions and display them
for (i, id) in enumerate(idx):
    if id < len(classes) and id < len(outp[0]):
        label = '{}. {}: {:.2f}%'.format(i+1, classes[id], outp[0][id] * 100)
        print(label)
        
        # Add label on the image for the top prediction (i==0)
        if i == 0:
            cv2.putText(image, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    else:
        print(f"Indice {id} hors limites ! Vérifiez votre modèle et vos classes.")

# Show the image with the top prediction label
cv2.imshow("Prediction", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
