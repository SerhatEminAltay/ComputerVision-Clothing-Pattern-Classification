# 🧠 Bilgisayarla Görme Projesi (TR)

Bu proje, **TensorFlow/Keras** ve **OpenCV** kullanarak kıyafet desenlerini sınıflandırır.

- **Egitim.py** → Modeli veri seti üzerinde eğitir ve `.h5` dosyası olarak kaydeder  
- **Test.py** → Eğitilmiş modeli kullanarak resim veya video üzerinde tahmin yapar  
- **label.txt** → Sınıf etiketlerini içerir  
- **myData/** → Eğitim verisi klasörleri (0/, 1/, 2/...)  

## 🔧 Çalıştırma

1. python BilgisayarlaGörmeProjesi/Egitim.py   # Modeli eğitmek için
2. python BilgisayarlaGörmeProjesi/Test.py     # Modeli test etmek için


⚠️ Not: `kiyafet_modeli.h5` dosyası boyutu nedeniyle repoya eklenmedi.  
Kendi modelinizi `Egitim.py` ile eğitebilirsiniz.

---

# 🧠 Computer Vision Project (EN)

This project uses **TensorFlow/Keras** and **OpenCV** to classify clothing patterns.

- **Egitim.py** → Trains the model and saves it as `.h5`  
- **Test.py** → Uses the trained model to make predictions on images or video  
- **label.txt** → Contains class labels  
- **myData/** → Training data folders (0/, 1/, 2/...)  

## 🔧 How to Run

1. python BilgisayarlaGörmeProjesi/Egitim.py   # To train the model
2. python BilgisayarlaGörmeProjesi/Test.py     # To test the model


⚠️ Note: The `kiyafet_modeli.h5` file is not included due to its size.  
You can train your own model using `Egitim.py`.
