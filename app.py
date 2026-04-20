from flask import Flask, render_template, request, redirect, url_for, session, flash
import os
import sqlite3
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)

app = Flask(__name__)
app.secret_key = "secret123"

UPLOAD_FOLDER = "uploads"
PLOT_FOLDER = "static/plots"
DB_NAME = "database.db"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PLOT_FOLDER, exist_ok=True)

# ---------------- DATABASE ----------------
def get_db():
    # conn = sqlite3.connect(DB_NAME)
    conn = sqlite3.connect(DB_NAME, timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            email TEXT UNIQUE,
            password TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            country TEXT,
            temperature REAL,
            humidity REAL,
            prediction TEXT
        )
    """)

    conn.commit()
    conn.close()


init_db()

# ---------------- GLOBAL STORAGE ----------------
MODEL = None
LABEL_ENCODERS = {}
SCALER = None
FEATURE_COLUMNS = []
TARGET_ENCODER = None
DATA_FILE_PATH = None
PROCESSED_DF = None


# ---------------- HOME ----------------
@app.route('/')
def index():
    return render_template('index.html')


# ---------------- REGISTER ----------------
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username'].strip()
        email = request.form['email'].strip()
        password = request.form['password']

        hashed_password = generate_password_hash(password)

        try:
            conn = get_db()
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO users (username, email, password) VALUES (?, ?, ?)",
                (username, email, hashed_password)
            )
            conn.commit()
            conn.close()

            flash("Registration successful. Please login.")
            return redirect(url_for('login'))

        except sqlite3.IntegrityError:
            flash("Username or email already exists.")
            return redirect(url_for('register'))

    return render_template('register.html')


# ---------------- LOGIN ----------------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email'].strip()
        password = request.form['password']

        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE email = ?", (email,))
        user = cur.fetchone()
        conn.close()

        if user and check_password_hash(user['password'], password):
            session['username'] = user['username']
            flash("Login successful")
            return redirect(url_for('dashboard'))
        else:
            flash("Invalid email or password")
            return redirect(url_for('login'))

    return render_template('login.html')


# ---------------- LOGOUT ----------------
@app.route('/logout')
def logout():
    session.clear()
    flash("Logged out successfully")
    return redirect(url_for('index'))


# ---------------- DASHBOARD ----------------
@app.route('/dashboard')
def dashboard():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html')


# ---------------- UPLOAD DATASET ----------------
@app.route('/upload', methods=['GET', 'POST'])
def upload():
    global DATA_FILE_PATH

    if 'username' not in session:
        return redirect(url_for('login'))

    rows_html = None

    if request.method == 'POST':
        if 'dataset' not in request.files:
            flash("No file selected")
            return redirect(url_for('upload'))

        file = request.files['dataset']

        if file.filename == '':
            flash("No file selected")
            return redirect(url_for('upload'))

        if file and file.filename.endswith('.csv'):
            filename = secure_filename(file.filename)
            path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(path)
            DATA_FILE_PATH = path

            try:
                df = pd.read_csv(path)
                sample_rows = df.sample(min(5, len(df)))
                rows_html = sample_rows.to_html(classes='table table-bordered', index=False)
                flash("Dataset uploaded successfully")
            except Exception as e:
                flash(f"Error reading CSV: {str(e)}")
        else:
            flash("Please upload a CSV file")

    return render_template('upload.html', rows_html=rows_html)


# ---------------- PREPROCESS DATASET ----------------
@app.route('/preprocess')
def preprocess():
    global DATA_FILE_PATH, PROCESSED_DF

    if 'username' not in session:
        return redirect(url_for('login'))

    if not DATA_FILE_PATH:
        flash("Please upload dataset first")
        return redirect(url_for('upload'))

    try:
        df = pd.read_csv(DATA_FILE_PATH)

        # Remove duplicates
        df = df.drop_duplicates()

        # Fill missing values
        for col in df.columns:
            if df[col].dtype == 'object':
                mode_val = df[col].mode()
                df[col] = df[col].fillna(mode_val[0] if not mode_val.empty else "Unknown")
            else:
                df[col] = df[col].fillna(df[col].mean())

        PROCESSED_DF = df

        preview = df.head(10).to_html(classes='table table-bordered', index=False)
        flash("Preprocessing completed successfully")
        return render_template('preprocess.html', preview=preview)

    except Exception as e:
        flash(f"Error during preprocessing: {str(e)}")
        return redirect(url_for('dashboard'))


# ---------------- TRAIN MODEL ----------------
@app.route('/train')
def train():
    global PROCESSED_DF, MODEL, LABEL_ENCODERS, SCALER, FEATURE_COLUMNS, TARGET_ENCODER

    if 'username' not in session:
        return redirect(url_for('login'))

    if PROCESSED_DF is None:
        flash("Please preprocess dataset first")
        return redirect(url_for('preprocess'))

    df = PROCESSED_DF.copy()

    # Find target column
    target_col = None
    possible_targets = ['Outbreak', 'outbreak', 'Disease', 'disease', 'Target', 'target']
    for col in possible_targets:
        if col in df.columns:
            target_col = col
            break

    if target_col is None:
        flash("Target column not found. Use one of: Outbreak, Disease, Target")
        return redirect(url_for('dashboard'))

    # Prepare X and y
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Drop unwanted columns
    drop_cols = []
    for col in X.columns:
        if col.lower() in ['link', 'description']:
            drop_cols.append(col)

    if drop_cols:
        X = X.drop(columns=drop_cols)

    # Encode categorical feature columns
    LABEL_ENCODERS = {}
    for col in X.columns:
        if X[col].dtype == 'object':
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            LABEL_ENCODERS[col] = le

    # Encode target
    TARGET_ENCODER = LabelEncoder()
    y_encoded = TARGET_ENCODER.fit_transform(y.astype(str))

    # Remove rare classes
    class_counts = pd.Series(y_encoded).value_counts()
    valid_classes = class_counts[class_counts >= 2].index

    if len(valid_classes) < 2:
        flash("Need at least 2 target classes with minimum 2 samples each for training")
        return redirect(url_for('dashboard'))

    mask = pd.Series(y_encoded).isin(valid_classes)
    X = X.iloc[mask.values]
    y_filtered = y.iloc[mask.values].astype(str)

    TARGET_ENCODER = LabelEncoder()
    y_encoded = TARGET_ENCODER.fit_transform(y_filtered)

    FEATURE_COLUMNS = list(X.columns)

    # Scale features
    SCALER = StandardScaler()
    X_scaled = SCALER.fit_transform(X)

    # Split
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
    except ValueError:
        flash("Dataset is too small or class distribution is poor. Add more rows for each outbreak class.")
        return redirect(url_for('dashboard'))

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Neural Network": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
    }

    results = {}

    for model_name, model in models.items():
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

            results[model_name] = {
                "model": model,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1
            }

            # Confusion Matrix
            cm = confusion_matrix(y_test, y_pred)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=TARGET_ENCODER.classes_)
            fig, ax = plt.subplots(figsize=(8, 6))
            disp.plot(cmap='Blues', ax=ax, xticks_rotation=45)
            plt.title(f'{model_name} - Confusion Matrix')
            plt.tight_layout()
            plt.savefig(os.path.join(PLOT_FOLDER, f"{model_name.lower().replace(' ', '_')}_cm.png"))
            plt.close()

        except Exception as e:
            flash(f"Error training {model_name}: {str(e)}")
            return redirect(url_for('dashboard'))

    if not results:
        flash("No model could be trained.")
        return redirect(url_for('dashboard'))

    # Best model
    best_model_name = max(results, key=lambda x: results[x]["accuracy"])
    MODEL = results[best_model_name]["model"]

    model_names = list(results.keys())
    accuracies = [results[m]["accuracy"] for m in model_names]
    precisions = [results[m]["precision"] for m in model_names]
    recalls = [results[m]["recall"] for m in model_names]
    f1_scores = [results[m]["f1_score"] for m in model_names]

    # Accuracy graph
    plt.figure(figsize=(8, 5))
    plt.bar(model_names, accuracies)
    plt.ylim(0, 1)
    plt.title("Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, "accuracy_comparison.png"))
    plt.close()

    # Precision graph
    plt.figure(figsize=(8, 5))
    plt.bar(model_names, precisions)
    plt.ylim(0, 1)
    plt.title("Precision Comparison")
    plt.ylabel("Precision")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, "precision_comparison.png"))
    plt.close()

    # Recall graph
    plt.figure(figsize=(8, 5))
    plt.bar(model_names, recalls)
    plt.ylim(0, 1)
    plt.title("Recall Comparison")
    plt.ylabel("Recall")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, "recall_comparison.png"))
    plt.close()

    # F1 graph
    plt.figure(figsize=(8, 5))
    plt.bar(model_names, f1_scores)
    plt.ylim(0, 1)
    plt.title("F1 Score Comparison")
    plt.ylabel("F1 Score")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, "f1_comparison.png"))
    plt.close()

    # Combined graph
    x = np.arange(len(model_names))
    width = 0.2

    plt.figure(figsize=(10, 6))
    plt.bar(x - 1.5 * width, accuracies, width, label='Accuracy')
    plt.bar(x - 0.5 * width, precisions, width, label='Precision')
    plt.bar(x + 0.5 * width, recalls, width, label='Recall')
    plt.bar(x + 1.5 * width, f1_scores, width, label='F1 Score')
    plt.xticks(x, model_names)
    plt.ylim(0, 1)
    plt.title("Algorithm Performance Comparison")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_FOLDER, "all_metrics_comparison.png"))
    plt.close()

    # Feature importance
    for model_name in ["Random Forest", "Decision Tree"]:
        model = results[model_name]["model"]
        if hasattr(model, "feature_importances_"):
            plt.figure(figsize=(10, 5))
            plt.bar(FEATURE_COLUMNS, model.feature_importances_)
            plt.xticks(rotation=45)
            plt.title(f"{model_name} - Feature Importance")
            plt.tight_layout()
            plt.savefig(os.path.join(PLOT_FOLDER, f"{model_name.lower().replace(' ', '_')}_feature_importance.png"))
            plt.close()

    final_results = {
        "best_model": best_model_name,
        "random_forest": {
            "accuracy": round(results["Random Forest"]["accuracy"] * 100, 2),
            "precision": round(results["Random Forest"]["precision"] * 100, 2),
            "recall": round(results["Random Forest"]["recall"] * 100, 2),
            "f1_score": round(results["Random Forest"]["f1_score"] * 100, 2),
        },
        "decision_tree": {
            "accuracy": round(results["Decision Tree"]["accuracy"] * 100, 2),
            "precision": round(results["Decision Tree"]["precision"] * 100, 2),
            "recall": round(results["Decision Tree"]["recall"] * 100, 2),
            "f1_score": round(results["Decision Tree"]["f1_score"] * 100, 2),
        },
        "neural_network": {
            "accuracy": round(results["Neural Network"]["accuracy"] * 100, 2),
            "precision": round(results["Neural Network"]["precision"] * 100, 2),
            "recall": round(results["Neural Network"]["recall"] * 100, 2),
            "f1_score": round(results["Neural Network"]["f1_score"] * 100, 2),
        }
    }

    flash(f"Training completed successfully. Best model: {best_model_name}")
    return render_template("train.html", results=final_results)


# ---------------- PREDICT ----------------
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    global MODEL, LABEL_ENCODERS, SCALER, FEATURE_COLUMNS, TARGET_ENCODER

    if 'username' not in session:
        return redirect(url_for('login'))

    if MODEL is None:
        flash("Please train the model first")
        return redirect(url_for('train'))

    prediction = None

    if request.method == 'POST':
        input_data = {}

        for col in FEATURE_COLUMNS:
            value = request.form.get(col)

            if col in LABEL_ENCODERS:
                le = LABEL_ENCODERS[col]
                try:
                    if value in le.classes_:
                        value = le.transform([value])[0]
                    else:
                        value = 0
                except:
                    value = 0
            else:
                try:
                    value = float(value)
                except:
                    value = 0

            input_data[col] = value

        input_df = pd.DataFrame([input_data])
        input_scaled = SCALER.transform(input_df)
        pred = MODEL.predict(input_scaled)[0]
        prediction = TARGET_ENCODER.inverse_transform([pred])[0]

        conn = get_db()
        cur = conn.cursor()

        country = request.form.get('Country', '')
        temperature = request.form.get('Temperature', 0)
        humidity = request.form.get('Humidity', 0)

        # cur.execute("""
        #     INSERT INTO prediction_history (username, country, temperature, humidity, prediction)
        #     VALUES (?, ?, ?, ?, ?)
        # """, (
        #     session['username'],
        #     country,
        #     temperature,
        #     humidity,
        #     prediction
        # ))
        # conn.commit()
        with sqlite3.connect(DB_NAME, timeout=10) as conn:
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO prediction_history (username, country, temperature, humidity, prediction)
                VALUES (?, ?, ?, ?, ?)
            """, (
                session['username'],
                country,
                temperature,
                humidity,
                prediction
            ))
            conn.commit()
        conn.close()

    return render_template('predict.html', feature_columns=FEATURE_COLUMNS, prediction=prediction)


# ---------------- HISTORY ----------------
@app.route('/history')
def history():
    if 'username' not in session:
        return redirect(url_for('login'))

    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT * FROM prediction_history WHERE username=?", (session['username'],))
    rows = cur.fetchall()
    conn.close()

    return render_template('history.html', rows=rows)


if __name__ == '__main__':
    # app.run(debug=True)
    app.run(debug=True, threaded=False)
