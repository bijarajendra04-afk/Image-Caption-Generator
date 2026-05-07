# 🖼️ Image Caption Generator

An **Image Caption Generator** is a Deep Learning project that automatically generates meaningful captions for images.  
This project combines **Computer Vision** and **Natural Language Processing (NLP)** to understand the content of an image and describe it in human-readable text.

---

## 📌 Features
- Upload an image and generate a caption automatically
- Uses **ResNet50** for image feature extraction
- Converts image features into descriptive text
- Interactive and user-friendly frontend
- Deep learning-based caption prediction system

---

## 🚀 Tech Stack
- **Python**
- **TensorFlow / Keras**
- **NumPy**
- **PIL (Python Imaging Library)**
- **Gradio**
- **ResNet50**

---

## 🧠 How It Works
1. The user uploads an image.
2. The image is preprocessed and passed through **ResNet50**.
3. ResNet50 extracts important visual features.
4. Features are passed to the caption generation model.
5. The model predicts captions word by word.
6. Final caption is displayed to the user.

---

## 📂 Project Structure

```bash
Image-Caption-Generator/
│── app.py
│── new_att_model_epoch_20 (1).h5
│── tokenizer.pkl
│── features.pkl
│── requirements.txt
│── README.md
```

---

## 📥 Model Download

Due to large file size, the trained model is hosted on Google Drive.

👉 **Download here:**  
[Google Drive Model Link](https://drive.google.com/file/d/1B2_l1LEaIS0oDELK4HsAZWL-BiZ5OSut/view?usp=sharing)

### After downloading:
- Rename the file (if needed) to:  
  `new_att_model_epoch_20 (1).h5`
- Place it in the **project root directory**

---

## ⚙️ Installation

### 1️⃣ Clone the repository
```bash
git clone https://github.com/your-username/Image-Caption-Generator.git
cd Image-Caption-Generator
```

### 2️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 3️⃣ Run the project
```bash
python app.py
```

---

## 🖼️ Example

<img width="1156" height="852" alt="image" src="https://github.com/user-attachments/assets/20b31e98-6fbe-4960-aae6-9709c34fa34a" />
<img width="1124" height="862" alt="image" src="https://github.com/user-attachments/assets/692d24ca-6201-437a-b1e9-c9a17473f663" />


---

## 🎯 Objective

To generate accurate and meaningful captions for images using deep learning techniques by combining **CNN** and **sequence models**.

---

## 📈 Future Improvements
- Add **Attention Mechanism** improvements
- Use **Beam Search**
- Train on larger datasets like **MS COCO**
- Deploy on cloud platforms
