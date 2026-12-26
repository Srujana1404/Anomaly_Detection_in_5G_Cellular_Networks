# Anomaly Detection in 5G Cellular Networks Using Machine Learning

A Django-based web application that trains a machine learning ensemble to classify 5G cellular network activity as normal or anomalous.

## Overview

The system generates a synthetic 5G cellular dataset, preprocesses its categorical and numerical features, trains an ensemble classifier, and exposes the trained model through a web interface. It includes separate user and administrator modules.

## Features

- User registration and login
- Administrator approval of registered users
- Synthetic 5G cellular network dataset generation
- Data preprocessing with label encoders and standard scaling
- Ensemble model training
- Normal/anomalous prediction for new network inputs
- Training performance metrics
- SQLite database storage

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python | Application and machine learning logic |
| Django 4.2 | Web framework |
| scikit-learn | Encoders, classifiers, and evaluation metrics |
| pandas | Dataset creation and preprocessing |
| NumPy | Synthetic data generation |
| Joblib | Model and preprocessor serialization |
| SQLite | Application database |
| HTML and CSS | User interface |

## Machine Learning Workflow

The training page performs the following steps:

1. Generates 10,000 synthetic network records.
2. Creates approximately 10 percent anomalous records.
3. Saves the generated dataset in `users/models/Cellular_Dataset_5G_Anomaly_Detection.csv`.
4. Encodes `Network_ID`, `Device_Type`, and `Connection_Status`.
5. Standardizes `Data_Usage_MB` and `Latency_ms`.
6. Splits the data into training and test sets using an 80/20 ratio.
7. Trains a hard-voting ensemble consisting of:
   - AdaBoost
   - Decision Tree
   - Extra Trees
8. Reports accuracy, precision, recall, and F1 score.
9. Saves the model and preprocessing artifacts in `users/models/`.

The prediction page accepts network ID, device type, data usage, latency, and connection status. It returns either **Normal** or **Anomalous**.

## Project Structure

```text
Anomaly_Detection_in_5G_Cellular_Networks/
├── Anomaly_Detection_in_5G_Cellular_Networks/
│   ├── settings.py
│   ├── urls.py
│   └── views.py
├── admins/
│   ├── models.py
│   ├── views.py
│   └── migrations/
├── users/
│   ├── models.py
│   ├── views.py
│   ├── migrations/
│   └── models/
├── Templates/
│   ├── admin/
│   ├── users/
│   ├── static/
│   └── *.html
├── media/
├── db.sqlite3
├── manage.py
├── requirements.txt.txt
└── ReadMe.md
```

## Prerequisites

- Python 3.10 or 3.11
- pip
- A virtual environment is recommended

## Installation

### 1. Open the project directory

```powershell
cd C:\Srujana_Storage\Anomaly_Detection_in_5G_Cellular_Networks_Using_Machine_Learning\CODE\Anomaly_Detection_in_5G_Cellular_Networks
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
.venv\Scripts\activate.bat
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### 4. Install the required packages

Install the core packages directly:

```powershell
python -m pip install --upgrade pip
python -m pip install Django==4.2 pandas numpy scikit-learn joblib
```

The repository also contains a dependency snapshot named `requirements.txt.txt`. It is not a standard pip requirements file because it contains an environment package listing rather than only `package==version` entries. Create a standard requirements file before using `pip install -r`:

```text
Django==4.2
joblib
numpy
pandas
scikit-learn
```

### 5. Apply database migrations

```powershell
python manage.py migrate
```

### 6. Start the Django development server

```powershell
python manage.py runserver
```

Open `http://127.0.0.1:8000/` in a browser.

## Application Usage

### Register and log in

1. Open the registration page.
2. Enter a name, email, login ID, mobile number, and valid password.
3. Wait for an administrator to activate the account.
4. Log in after the account status is changed to `Active`.

Password requirements:

- At least 8 characters
- One uppercase letter
- One lowercase letter
- One digit
- One special character

### Administrator login

The development credentials are defined in `admins/views.py`:

| Field | Value |
| --- | --- |
| Username | `admin` |
| Password | `admin` |

Use these credentials only in development. They should be replaced with environment-based credentials and Django authentication before deployment.

### Train the model

Log in as an approved user and open the training page. Training creates a fresh synthetic dataset and overwrites the model and preprocessing files in `users/models/`.

### Make a prediction

Open the prediction page and provide:

| Input | Example |
| --- | --- |
| Network ID | `NID_001` |
| Device Type | `Smartphone`, `IoT`, `Tablet`, or `Unknown` |
| Data Usage | `5.0` MB |
| Latency | `3.0` ms |
| Connection Status | `Connected`, `Congested`, or `Dropped` |

Run training before the first prediction. The prediction page checks for all required model and encoder files.

## Main Routes

| Route | Purpose |
| --- | --- |
| `/` | Home page |
| `/userRegisterForm` | User registration |
| `/userLoginForm` | User login |
| `/adminLoginForm` | Administrator login |
| `/adminHome` | Administrator dashboard |
| `/userList` | Registered user management |
| `/training` | Train the model |
| `/prediction` | Run an anomaly prediction |

## Useful Django Commands

```powershell
python manage.py check
python manage.py makemigrations
python manage.py migrate
python manage.py runserver
python manage.py test
```

## Security and Deployment Notes

This project is configured for local development and is not production-ready as-is. Before deployment:

- Replace the Django `SECRET_KEY` and remove hard-coded credentials.
- Set `DEBUG=False`.
- Configure `ALLOWED_HOSTS`.
- Use Django's authentication and password hashing system.
- Store database and application secrets in environment variables.
- Add route-level authorization and session protection.
- Use HTTPS and appropriate security middleware settings.
- Replace the synthetic training data with validated real network data.

## Author

**Kusuma Srujana**


