from django.shortcuts import render
from django.http import JsonResponse
from .models import userRegisteredTable
from django.core.exceptions import ValidationError
from django.contrib import messages
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import os

def userRegisterCheck(request):
    if request.method == "POST":
        name = request.POST.get("name")
        email = request.POST.get("email")
        username = request.POST.get("loginId")
        mobile = request.POST.get("mobile")
        password = request.POST.get("password")

        # Create an instance of the model
        user = userRegisteredTable(
            name=name,
            email=email,
            loginid=username,
            mobile=mobile,
            password=password,
        )

        try:
            # Validate using model field validators
            user.full_clean()
            # Save to DB
            user.save()
            messages.success(request, 'Registration successfully done, please wait for admin approval')
            return render(request, "userRegisterForm.html")

        except ValidationError as ve:
            # Get a list of error messages to display
            error_messages = []
            for field, errors in ve.message_dict.items():
                for error in errors:
                    error_messages.append(f"{field.capitalize()}: {error}")
            messages.error(request, " ".join(error_messages))
            return render(request, "userRegisterForm.html")

        except Exception as e:
            # Handle other exceptions (like unique constraint fails)
            messages.error(request, str(e))
            return render(request, "userRegisterForm.html")

    return render(request, "userRegisterForm.html")

def userLoginCheck(request):
    if request.method == 'POST':
        username = request.POST.get('userUsername')
        password = request.POST.get('userPassword')

        try:
            user = userRegisteredTable.objects.get(loginid=username, password=password)
            if user.status == 'Active':
                request.session['id'] = user.id
                request.session['name'] = user.name
                request.session['email'] = user.email
                return render(request, 'users/userHome.html')
            else:
                messages.error(request, 'Status not activated, please wait for admin approval')
                return render(request, 'userLoginForm.html')
        except userRegisteredTable.DoesNotExist:
            messages.error(request, 'Invalid details, please check your credentials or register')
            return render(request, 'userLoginForm.html')
    return render(request, 'userLoginForm.html')

def userHome(request):
    if not request.session.get('id'):
        messages.error(request, 'Please login to access this page')
        return render(request, 'userLoginForm.html')
    return render(request, 'users/userHome.html')
def Training(request):
    context = {}
    try:
        # Define model directory
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        MODEL_DIR = os.path.join(BASE_DIR, 'models')
        os.makedirs(MODEL_DIR, exist_ok=True)

        # Step 1: Generate Synthetic Cellular Dataset
        np.random.seed(42)
        n_records = 10000
        anomaly_ratio = 0.1
        start_time = datetime(2025, 5, 15, 12, 0, 0)

        data = {
            "Timestamp": [start_time + timedelta(seconds=i) for i in range(n_records)],
            "Network_ID": [f"NID_{str(np.random.randint(1, 11)).zfill(3)}" for _ in range(n_records)],
            "Device_Type": np.random.choice(["Smartphone", "IoT", "Tablet", "Unknown"], size=n_records, p=[0.4, 0.3, 0.2, 0.1]),
            "Data_Usage_MB": np.random.uniform(0.5, 20, n_records),
            "Latency_ms": np.random.uniform(1, 10, n_records),
            "Connection_Status": np.random.choice(["Connected", "Congested", "Dropped"], size=n_records, p=[0.8, 0.15, 0.05]),
            "Label": np.random.choice([0, 1], size=n_records, p=[1 - anomaly_ratio, anomaly_ratio])
        }

        df = pd.DataFrame(data)
        anomaly_indices = df[df["Label"] == 1].index
        df.loc[anomaly_indices, "Data_Usage_MB"] = np.random.uniform(50, 100, len(anomaly_indices))
        df.loc[anomaly_indices, "Latency_ms"] = np.random.uniform(20, 100, len(anomaly_indices))
        df.loc[anomaly_indices, "Connection_Status"] = np.random.choice(["Congested", "Dropped"], size=len(anomaly_indices), p=[0.7, 0.3])
        df.loc[anomaly_indices, "Device_Type"] = np.random.choice(["Unknown", "Smartphone", "IoT"], size=len(anomaly_indices), p=[0.6, 0.2, 0.2])

        # Save dataset
        dataset_path = os.path.join(MODEL_DIR, "Cellular_Dataset_5G_Anomaly_Detection.csv")
        df.to_csv(dataset_path, index=False)

        # Step 2: Preprocessing
        df = df.drop("Timestamp", axis=1)
        le_network = LabelEncoder()
        le_device = LabelEncoder()
        le_status = LabelEncoder()
        df["Network_ID"] = le_network.fit_transform(df["Network_ID"])
        df["Device_Type"] = le_device.fit_transform(df["Device_Type"])
        df["Connection_Status"] = le_status.fit_transform(df["Connection_Status"])

        # Save encoders and classes
        joblib.dump(le_network, os.path.join(MODEL_DIR, "le_network.joblib"))
        joblib.dump(le_device, os.path.join(MODEL_DIR, "le_device.joblib"))
        joblib.dump(le_status, os.path.join(MODEL_DIR, "le_status.joblib"))
        joblib.dump(list(le_network.classes_), os.path.join(MODEL_DIR, "le_network_classes.joblib"))
        joblib.dump(list(le_device.classes_), os.path.join(MODEL_DIR, "le_device_classes.joblib"))
        joblib.dump(list(le_status.classes_), os.path.join(MODEL_DIR, "le_status_classes.joblib"))

        X = df.drop("Label", axis=1)
        y = df["Label"]
        scaler = StandardScaler()
        X[["Data_Usage_MB", "Latency_ms"]] = scaler.fit_transform(X[["Data_Usage_MB", "Latency_ms"]])
        joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # Step 3: Train Ensemble Model
        adaboost = AdaBoostClassifier(n_estimators=50, random_state=42)
        dt = DecisionTreeClassifier(random_state=42)
        extra_tree = ExtraTreesClassifier(n_estimators=100, random_state=42)
        ensemble2 = VotingClassifier(estimators=[("adaboost", adaboost), ("dt", dt), ("extra_tree", extra_tree)], voting="hard")
        ensemble2.fit(X_train, y_train)

        # Evaluate model
        y_pred = ensemble2.predict(X_test)
        metrics = {
            'accuracy': round(accuracy_score(y_test, y_pred), 4),
            'precision': round(precision_score(y_test, y_pred), 4),
            'recall': round(recall_score(y_test, y_pred), 4),
            'f1_score': round(f1_score(y_test, y_pred), 4),
            'dataset_size': n_records,
            'anomaly_ratio': anomaly_ratio,
            'model_type': 'Voting Classifier (AdaBoost, Decision Tree, Extra Trees)'
        }

        # Save model
        joblib.dump(ensemble2, os.path.join(MODEL_DIR, "ensemble2_model.joblib"))

        context['message'] = "Training completed successfully. Model and preprocessors saved."
        context['metrics'] = metrics
        return render(request, 'users/training.html', context)

    except Exception as e:
        context['error'] = f"Error during training: {str(e)}"
        return render(request, 'users/training.html', context)

def Prediction(request):
    context = {}
    if request.method == "POST":
        try:
            # Define model directory
            BASE_DIR = os.path.dirname(os.path.abspath(__file__))
            MODEL_DIR = os.path.join(BASE_DIR, 'models')

            # Check required files
            required_files = [
                "le_network.joblib", "le_device.joblib", "le_status.joblib",
                "le_network_classes.joblib", "le_device_classes.joblib", "le_status_classes.joblib",
                "scaler.joblib", "ensemble2_model.joblib"
            ]
            for file in required_files:
                if not os.path.exists(os.path.join(MODEL_DIR, file)):
                    context['error'] = f"Required file '{file}' not found. Run training first."
                    return render(request, 'users/prediction.html', context)

            # Load preprocessors
            le_network = joblib.load(os.path.join(MODEL_DIR, "le_network.joblib"))
            le_device = joblib.load(os.path.join(MODEL_DIR, "le_device.joblib"))
            le_status = joblib.load(os.path.join(MODEL_DIR, "le_status.joblib"))
            scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
            network_classes = joblib.load(os.path.join(MODEL_DIR, "le_network_classes.joblib"))
            device_classes = joblib.load(os.path.join(MODEL_DIR, "le_device_classes.joblib"))
            status_classes = joblib.load(os.path.join(MODEL_DIR, "le_status_classes.joblib"))

            # Parse form input
            new_data = pd.DataFrame([{
                "Network_ID": request.POST.get("Network_ID", "NID_001"),
                "Device_Type": request.POST.get("Device_Type", "Smartphone"),
                "Data_Usage_MB": float(request.POST.get("Data_Usage_MB", 5.0)),
                "Latency_ms": float(request.POST.get("Latency_ms", 3.0)),
                "Connection_Status": request.POST.get("Connection_Status", "Connected")
            }])
            context['input_data'] = new_data.to_dict(orient='records')[0]

            # Preprocess new data
            new_data = new_data.copy()
            default_network = network_classes[0]
            default_device = device_classes[0]
            default_status = status_classes[0]
            new_data["Network_ID"] = new_data["Network_ID"].apply(lambda x: x if x in network_classes else default_network)
            new_data["Device_Type"] = new_data["Device_Type"].apply(lambda x: x if x in device_classes else default_device)
            new_data["Connection_Status"] = new_data["Connection_Status"].apply(lambda x: x if x in status_classes else default_status)

            new_data["Network_ID"] = le_network.transform(new_data["Network_ID"])
            new_data["Device_Type"] = le_device.transform(new_data["Device_Type"])
            new_data["Connection_Status"] = le_status.transform(new_data["Connection_Status"])
            new_data[["Data_Usage_MB", "Latency_ms"]] = scaler.transform(new_data[["Data_Usage_MB", "Latency_ms"]])

            # Load and predict with Ensemble 2
            model = joblib.load(os.path.join(MODEL_DIR, "ensemble2_model.joblib"))
            prediction = model.predict(new_data)
            context['prediction'] = "Normal" if prediction[0] == 0 else "Anomalous"

            return render(request, 'users/prediction.html', context)

        except Exception as e:
            context['error'] = f"Error during prediction: {str(e)}"
            return render(request, 'users/prediction.html', context)
    return render(request, 'users/prediction.html', context)