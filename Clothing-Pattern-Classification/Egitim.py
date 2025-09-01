import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

dataset_path = r"C:\Users\user\Desktop\EnİyiTanıyan1\myData"
label_file_path = r"C:\Users\user\Desktop\EnİyiTanıyan1\label.txt"

labels = {}
with open(label_file_path, 'r') as f:
    for line in f:
        idx, name = line.strip().split(' ', 1)
        labels[int(idx)] = name

print("Etiketler:", labels)

images = []
image_labels = []

for class_id, class_name in labels.items():
    class_dir = os.path.join(dataset_path, str(class_id))
    if os.path.exists(class_dir):
        for img_name in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_name)
            img = tf.keras.preprocessing.image.load_img(img_path, target_size=(224, 224))  
            img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0  
            images.append(img_array)
            image_labels.append(class_id)
    else:
        print(f"Uyarı: {class_dir} klasörü bulunamadı!")

images = np.array(images)
image_labels = np.array(image_labels)

num_classes = len(labels)
image_labels = tf.keras.utils.to_categorical(image_labels, num_classes=num_classes)

X_train, X_test, y_train, y_test = train_test_split(images, image_labels, test_size=0.2, random_state=42)

datagen = ImageDataGenerator(rotation_range=15, width_shift_range=0.1, height_shift_range=0.1, horizontal_flip=True)
datagen.fit(X_train)

def iou_metric(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    
    intersection = tf.reduce_sum(tf.multiply(y_true, y_pred))
    union = tf.reduce_sum(tf.add(y_true, y_pred)) - intersection
    return intersection / (union + tf.keras.backend.epsilon())

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', 
              loss='categorical_crossentropy', 
              metrics=['accuracy', tf.keras.metrics.Precision(name='precision'),
                       tf.keras.metrics.Recall(name='recall'), iou_metric])


history = model.fit(datagen.flow(X_train, y_train, batch_size=32), epochs=10, validation_data=(X_test, y_test))

model.save("kiyafet_modeli.h5")
print("Model başarıyla eğitildi ve kaydedildi!")

def plot_metrics(history):
    epochs = range(1, len(history.history['accuracy']) + 1)
    
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.plot(epochs, history.history['accuracy'], label='Training Accuracy')
    plt.plot(epochs, history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(2, 2, 2)
    plt.plot(epochs, history.history['precision'], label='Training Precision')
    plt.plot(epochs, history.history['val_precision'], label='Validation Precision')
    plt.title('Precision')
    plt.xlabel('Epochs')
    plt.ylabel('Precision')
    plt.legend()

    plt.subplot(2, 2, 3)
    plt.plot(epochs, history.history['recall'], label='Training Recall')
    plt.plot(epochs, history.history['val_recall'], label='Validation Recall')
    plt.title('Recall')
    plt.xlabel('Epochs')
    plt.ylabel('Recall')
    plt.legend()

    plt.subplot(2, 2, 4)
    plt.plot(epochs, history.history['iou_metric'], label='Training IoU')
    plt.plot(epochs, history.history['val_iou_metric'], label='Validation IoU')
    plt.title('IoU')
    plt.xlabel('Epochs')
    plt.ylabel('IoU')
    plt.legend()

    plt.tight_layout()
    plt.show()

plot_metrics(history)

final_metrics = {
    'accuracy': history.history['val_accuracy'][-1],
    'precision': history.history['val_precision'][-1],
    'recall': history.history['val_recall'][-1],
    'iou': history.history['val_iou_metric'][-1]
}

print("\nEğitim Sonuçları:")
print(f"Accuracy: {final_metrics['accuracy']:.4f}")
print(f"Precision: {final_metrics['precision']:.4f}")
print(f"Recall: {final_metrics['recall']:.4f}")
print(f"IoU: {final_metrics['iou']:.4f}")