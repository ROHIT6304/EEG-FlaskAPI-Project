# ==========================================================
# 🧠 MENTAL STATE PORTAL — FINAL FLASK APP
# ==========================================================

from flask import Flask, render_template, request, redirect, url_for, session, flash
from flask_sqlalchemy import SQLAlchemy
from flask_mail import Mail, Message
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime, timedelta
from dotenv import load_dotenv
import os, random, numpy as np, pandas as pd, joblib, matplotlib
import traceback

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
plt.rcParams['font.family'] =  'Segoe UI Emoji'

# ==========================================================
# EEGNet Imports
# ==========================================================
from eegnet_inference import (
    load_eegnet_model,
    preprocess_csv_for_eegnet,
    preprocess_eeg_input,
    predict_eeg_state
)

# ==========================================================
# APP CONFIGURATION
# ==========================================================
load_dotenv()
app = Flask(__name__)
app.secret_key = "supersecretkey"

# Database setup
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Email configuration (for OTP)
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USERNAME'] = os.getenv("MAIL_USERNAME")
app.config['MAIL_PASSWORD'] = os.getenv("MAIL_PASSWORD")
mail = Mail(app)

os.makedirs("static/plots", exist_ok=True)
os.makedirs("static/uploads", exist_ok=True)

# ==========================================================
# DATABASE MODELS
# ==========================================================
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class OTP(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), nullable=False)
    otp_code = db.Column(db.String(6), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

with app.app_context():
    db.create_all()

# ==========================================================
# LOAD EEGNET MODEL
# ==========================================================
eegnet_model = load_eegnet_model("eegnet_model.h5")

# ==========================================================
# AUTH ROUTES
# ==========================================================
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        user = User.query.filter_by(email=email).first()

        if not user:
            flash('❌ Email not registered. Please sign up first.', 'danger')
            return redirect(url_for('signup'))

        if check_password_hash(user.password, password):
            session['user_id'] = user.id
            session['username'] = user.username
            session['email'] = user.email  # ✅ Needed for sending EEG prediction emails
            flash(f'✅ Welcome back, {user.username}!', 'success')
            return redirect(url_for('index'))
        else:
            flash('⚠️ Invalid email or password.', 'warning')
            return redirect(url_for('login'))

    return render_template('login.html')


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = generate_password_hash(request.form['password'])

        existing = User.query.filter((User.username == username) | (User.email == email)).first()
        if existing:
            flash('⚠️ Username or Email already exists!', 'warning')
            return redirect(url_for('signup'))

        new_user = User(username=username, email=email, password=password)
        db.session.add(new_user)
        db.session.commit()
        flash('🎉 Account created successfully! Please login.', 'success')
        return redirect(url_for('login'))

    return render_template('signup.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('👋 Logged out successfully.', 'info')
    return redirect(url_for('login'))


@app.route('/delete_account', methods=['POST'])
def delete_account():
    if 'user_id' not in session:
        flash('Please log in first.', 'warning')
        return redirect(url_for('login'))

    user = User.query.get(session['user_id'])
    if user:
        db.session.delete(user)
        db.session.commit()
        session.clear()
        flash('🗑️ Account deleted permanently.', 'info')
    return redirect(url_for('signup'))

# ==========================================================
# PASSWORD RESET (OTP)
# ==========================================================
@app.route('/forgot_password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form['email']
        user = User.query.filter_by(email=email).first()
        if not user:
            flash("❌ Email not registered.", "danger")
            return redirect(url_for('signup'))

        otp_code = str(random.randint(100000, 999999))
        otp_entry = OTP(email=email, otp_code=otp_code)
        db.session.add(otp_entry)
        db.session.commit()

        msg = Message('🔐 Reset your password - Mental State Portal',
                      sender=app.config['MAIL_USERNAME'],
                      recipients=[email])
        msg.body = f"Your OTP code is: {otp_code}\nThis OTP expires in 5 minutes.\n\n- Mental State Portal"
        mail.send(msg)

        flash("✅ OTP sent to your email address.", "success")
        return redirect(url_for('verify_otp', email=email))

    return render_template('forgot_password.html')


@app.route('/verify_otp', methods=['GET', 'POST'])
def verify_otp():
    email = request.args.get('email')
    if request.method == 'POST':
        entered_otp = request.form['otp']
        otp_record = OTP.query.filter_by(email=email, otp_code=entered_otp).order_by(OTP.id.desc()).first()

        if otp_record:
            if datetime.utcnow() - otp_record.created_at > timedelta(minutes=5):
                flash("⏰ OTP expired! Please request a new one.", "danger")
                return redirect(url_for('forgot_password'))
            flash("✅ OTP verified! You can reset your password.", "success")
            return redirect(url_for('reset_password', email=email))
        else:
            flash("❌ Invalid OTP. Try again.", "danger")

    return render_template('verify_otp.html', email=email)


@app.route('/reset_password', methods=['GET', 'POST'])
def reset_password():
    email = request.args.get('email')
    if request.method == 'POST':
        new_password = generate_password_hash(request.form['password'])
        user = User.query.filter_by(email=email).first()

        if user:
            user.password = new_password
            db.session.commit()
            flash("🎉 Password updated successfully! Please log in.", "success")
            return redirect(url_for('login'))
        flash("❌ Something went wrong.", "danger")
        return redirect(url_for('signup'))

    return render_template('reset_password.html', email=email)

# ==========================================================
# DASHBOARD
# ==========================================================
@app.route('/')
def index():
    if 'user_id' not in session:
        flash('Please log in to access your dashboard.', 'warning')
        return redirect(url_for('login'))
    return render_template('index.html', username=session.get('username'))

# ==========================================================
# EEGNET PREDICTION (CSV / NPY INPUT) — FINAL VERSION
# ==========================================================
import traceback

@app.route('/predict_eeg', methods=['POST'])
def predict_eeg():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    file = request.files.get('file_eeg')
    if not file:
        flash("❌ No EEG file uploaded.", "danger")
        return redirect(url_for('index'))

    try:
        # --------------------------------------------------
        # 🧾 STEP 1: Save the uploaded file temporarily
        # --------------------------------------------------
        filename = file.filename.lower()
        temp_path = os.path.join("static/uploads", filename)
        file.save(temp_path)

        # --------------------------------------------------
        # ⚙️ STEP 2: Auto-detect and preprocess EEG file
        # --------------------------------------------------
        if filename.endswith(".csv"):
            df = pd.read_csv(temp_path)
            data = preprocess_csv_for_eegnet(temp_path)
        elif filename.endswith(".npy"):
            raw_data = np.load(temp_path)
            df = pd.DataFrame(raw_data)
            data = preprocess_eeg_input(raw_data)
        else:
            flash("⚠️ Unsupported file format. Please upload .csv or .npy.", "warning")
            return redirect(url_for('index'))

        flash("✅ EEG file normalized and resized automatically.", "info")

        # --------------------------------------------------
        # 🧠 STEP 3: Predict EEG mental state
        # --------------------------------------------------
        result = predict_eeg_state(eegnet_model, data)

        # --------------------------------------------------
        # 📈 STEP 4: Plot the EEG waveform
        # --------------------------------------------------
        import matplotlib.pyplot as plt
        import numpy as np

        # 📈 EEG Plot (improved visualization like training plot)
        plt.style.use('default')
        plt.figure(figsize=(8, 4))

        # Ensure correct orientation
        if df.shape[0] != 32 and df.shape[1] == 32:
            df = df.T

        # ✅ Do NOT resample or truncate — keep full 200 samples if available
        if df.shape[1] > 200:
            df = df.iloc[:, :200]  # only for large CSVs

        # Normalize for visual clarity
        df = df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1) + 1e-6, axis=0)

        num_channels = df.shape[0]
        time_points = df.shape[1]
        colors = plt.cm.tab20(np.linspace(0, 1, num_channels))

        for ch in range(num_channels):
            plt.plot(np.arange(time_points), df.iloc[ch, :].values, color=colors[ch], linewidth=0.8, alpha=0.9)

        plt.xlabel("Time (samples)", fontsize=11)
        plt.ylabel("Amplitude (normalized)", fontsize=11)
        plt.title("EEG Waveform (32 Channels)", fontsize=12)
        plt.ylim(-3, 3)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout(rect=[0, 0, 1, 1])

        eeg_plot_path = "static/plots/eeg_waveform.png"
        plt.savefig(eeg_plot_path, dpi=130, facecolor="white")
        plt.close()

        # Clean up uploaded file
        os.remove(temp_path)

        # --------------------------------------------------
        # 🧾 STEP 5: Render the result page
        # --------------------------------------------------
        return render_template(
            'result.html',
            result=f"🧠 EEG Model Prediction: {result}",
            plot_url=eeg_plot_path,
            model_type='eeg'
        )

    except Exception as e:
        print("\n❌ ERROR in /predict_eeg route:")
        traceback.print_exc()
        flash(f"⚠️ EEG Prediction Failed: {str(e)}", "danger")
        return redirect(url_for('index'))

# ==========================================================
# SVM MACHINE LEARNING PREDICTION (unchanged)
# ==========================================================
@app.route('/predict_ml', methods=['POST'])
def predict_ml():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    file = request.files.get('file_ml')
    if not file:
        flash("❌ No CSV file uploaded.", "danger")
        return redirect(url_for('index'))

    try:
        df = pd.read_csv(file)
        if 'Label' in df.columns:
            flash("❌ CSV should NOT contain 'Label' column during prediction.", "danger")
            return redirect(url_for('index'))

        if not os.path.exists("svm_model.pkl") or not os.path.exists("scaler.pkl"):
            flash("⚠️ Model or Scaler file missing.", "warning")
            return redirect(url_for('index'))

        svm_clf = joblib.load("svm_model.pkl")
        scaler = joblib.load("scaler.pkl")

        X_scaled = scaler.transform(df)
        y_pred = svm_clf.predict(X_scaled)

        output_df = df.copy()
        output_df['Predicted_Label'] = y_pred
        output_path = "static/predicted_output.csv"
        output_df.to_csv(output_path, index=False)

        idx = np.random.randint(0, len(y_pred))
        sample_features = pd.Series(X_scaled[idx])
        class_map = {0: "Not Stress", 1: "Stress", 2: "Neutral/Calm"}
        label_text = class_map.get(int(y_pred[idx]), f"Class {int(y_pred[idx])}")

        plt.figure(figsize=(6, 2.8))
        plt.plot(range(len(sample_features)), sample_features.values, color='purple')
        plt.title(f"EEG Feature Plot (Predicted: {label_text})")
        plt.xlabel("Feature Index")
        plt.ylabel("Amplitude")
        plt.grid(True, linestyle='--', alpha=0.6)
        ml_plot_path = "static/plots/ml_predictions.png"
        plt.tight_layout()
        plt.savefig(ml_plot_path, dpi=150)
        plt.close()

        result_text = (
            f"SVM Predictions completed for {len(y_pred)} samples.<br>"
            f"<a href='/{output_path}' download>📄 Download predictions</a>"
        )

        return render_template(
            'result.html',
            result=result_text,
            plot_url=ml_plot_path,
            model_type='ml'  # ✅ Added this
        )


    except Exception as e:
        flash(f"Error processing CSV: {str(e)}", "danger")
        return redirect(url_for('index'))

# ==========================================================
# SEND EMAIL (EEG & ML Prediction Results Separately)
# ==========================================================

def generate_health_advice(result):
    """Generate personalized advice text based on mental state."""
    result_lower = str(result).lower()
    if "Relaxed" in result_lower or "normal" in result_lower or "relax" in result_lower:
        return (
            "✅ You seem relaxed or calm.\n"
            "Keep maintaining your healthy lifestyle! 🧘‍♀️\n"
            "Regular meditation, balanced sleep, and light yoga will help sustain this state."
        )
    elif "stress" in result_lower or "Arithmetic" in result_lower:
        return (
            "⚠️ Your signals suggest elevated stress or mental activity.\n"
            "Consider taking a short break or practicing breathing exercises.\n"
            "If you frequently experience stress, consult a healthcare professional. 🩺"
        )
    else:
        return (
            "🧠 Mental state detected.\n"
            "Maintain mindfulness, regular rest, and mental exercises for balance."
        )


# ---------- EEG Prediction Email ----------
@app.route('/send_eeg_email', methods=['POST'])
def send_eeg_email():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    try:
        result = request.form.get('result')
        eeg_plot_path = request.form.get('plot_path')
        user_email = session.get('email')

        if not user_email:
            flash("⚠️ Email not found. Please log in again.", "warning")
            return redirect(url_for('index'))

        advice = generate_health_advice(result)

        msg = Message(
            subject='🧠 EEGNet Prediction Result - Mental State Portal',
            sender=app.config['MAIL_USERNAME'],
            recipients=[user_email]
        )

        msg.body = (
            f"Hello {session.get('username')},\n\n"
            f"Your EEG prediction result is ready!\n\n"
            f"Prediction: {result}\n"
            f"Model Used: EEGNet (CSV 32×200)\n"
            f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            f"{advice}\n\n"
            f"The EEG waveform plot is attached with this email.\n\n"
            f"Stay mindful and take care,\n"
            f"- Mental State Portal Team"
        )

        with app.open_resource(eeg_plot_path) as fp:
            msg.attach("EEG_Waveform.png", "image/png", fp.read())

        mail.send(msg)
        flash("📧 EEG result emailed successfully!", "success")
        return redirect(url_for('index'))

    except Exception as e:
        flash(f"⚠️ Failed to send EEG email: {str(e)}", "danger")
        return redirect(url_for('index'))


# ---------- ML (SVM) Prediction Email ----------
@app.route('/send_ml_email', methods=['POST'])
def send_ml_email():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    try:
        result = request.form.get('result')
        ml_plot_path = request.form.get('plot_path')
        user_email = session.get('email')

        if not user_email:
            flash("⚠️ Email not found. Please log in again.", "warning")
            return redirect(url_for('index'))

        advice = generate_health_advice(result)

        msg = Message(
            subject='🧠 SVM Prediction Result - Mental State Portal',
            sender=app.config['MAIL_USERNAME'],
            recipients=[user_email]
        )

        msg.body = (
            f"Hello {session.get('username')},\n\n"
            f"Your SVM model prediction result is ready!\n\n"
            f"Prediction: {result}\n"
            f"Model Used: Support Vector Machine (SVM)\n"
            f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            f"{advice}\n\n"
            f"The EEG feature plot is attached with this email.\n\n"
            f"Stay mindful and take care,\n"
            f"- Mental State Portal Team"
        )

        with app.open_resource(ml_plot_path) as fp:
            msg.attach("EEG_Feature_Plot.png", "image/png", fp.read())

        mail.send(msg)
        flash("📧 ML result emailed successfully!", "success")
        return redirect(url_for('index'))

    except Exception as e:
        flash(f"⚠️ Failed to send ML email: {str(e)}", "danger")
        return redirect(url_for('index'))


# ==========================================================
# MAIN ENTRY
# ==========================================================
if __name__ == '__main__':
    app.run(debug=True)
