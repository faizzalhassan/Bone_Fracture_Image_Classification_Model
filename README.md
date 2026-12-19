# Bone Fracture Image Classification

An **End-Semester Artificial Intelligence Course Project** that uses deep learning to classify X-ray images into two categories:

- Fractured
- Not Fractured

The project uses **EfficientNetB0** with a FastAPI backend and a web-based frontend.

## Project Team

**Group Members:**

- **Faizal Hassan** — [GitHub Profile](https://github.com/faizzalhassan)
- **Marvi Qamar** — [GitHub Profile](https://github.com/marviqamar)

**Instructors:**
- **AI Lab:** Sir Mubeen Channa
- **AI Theory:** Sir Muqtadar

## Technologies Used

- Python, TensorFlow / Keras
- EfficientNetB0
- FastAPI
- HTML, CSS, JavaScript

## Model Information

Three architectures were explored:

- MobileNetV2
- EfficientNetB0
- ResNet50

**Selected Model:** EfficientNetB0  
**Input Size:** 224 × 224  
**Test Accuracy:** 96.23%

## Project Structure

```text
Bone Fracture Image Classification/
├── backend/
├── frontend/
├── models/
├── training/
├── requirements.txt
├── .gitignore
└── README.md
```

The original datasets are not included in this repository.

## Installation & Usage

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd "Bone Fracture Image Classification"
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv
venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Start the backend**

```bash
uvicorn backend.main:app --reload
```

**5. Open the frontend**

Launch `frontend/index.html` using the VS Code Live Server extension.

API documentation: `http://127.0.0.1:8000/docs`

## Disclaimer

This project is developed strictly for educational purposes as part of our university AI course. It is not a medical diagnostic tool and must not be used for clinical decisions.