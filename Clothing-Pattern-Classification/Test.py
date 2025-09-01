import tensorflow as tf
import numpy as np
import cv2

model = tf.keras.models.load_model("kiyafet_modeli.h5")

labels = {0: "Ben", 1: "Yatay Cizgili Desen", 2: "Dikey Cizgili Desen", 3: "Duz Kiyafet (Desensiz)", 4: "Kareli", 5: "Puantiyeli"}

confidence_threshold = 50.0  

video_path = r"C:\Users\user\Desktop\BilgisayarlaGormeVideolari\deneme2.mp4"


cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Video dosyası açılamadı. Lütfen yolu kontrol edin.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video bitti veya okunamıyor.")
        break

    img = cv2.resize(frame, (224, 224))
    img_array = np.expand_dims(img / 255.0, axis=0)  

    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions, axis=1)[0]
    confidence = np.max(predictions) * 100  

    if confidence >= confidence_threshold:
        label = labels[predicted_class]
        cv2.putText(frame, f"Tahmin: {label} ({confidence:.2f}%)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "Tahmin: Belirsiz", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Video", frame)

    if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')):
        break

cap.release()
cv2.destroyAllWindows()

