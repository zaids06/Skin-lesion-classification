import os
import sqlite3
import hashlib
import secrets
from datetime import datetime

DB_PATH = os.path.abspath("skin_lesion_app.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS doctors (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        full_name TEXT NOT NULL,
        email TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        salt TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS patients (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_code TEXT NOT NULL UNIQUE,
        full_name TEXT NOT NULL,
        age INTEGER,
        gender TEXT,
        created_at TEXT NOT NULL
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        doctor_id INTEGER NOT NULL,
        patient_id INTEGER NOT NULL,
        prediction TEXT NOT NULL,
        confidence REAL NOT NULL,
        recommendation TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (doctor_id) REFERENCES doctors(id),
        FOREIGN KEY (patient_id) REFERENCES patients(id)
    )
    """)

    conn.commit()
    conn.close()


def hash_password(password: str, salt: str) -> str:
    hashed = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        100000
    )
    return hashed.hex()


def register_doctor(full_name: str, email: str, password: str):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("SELECT id FROM doctors WHERE email = ?", (email,))
    existing = cur.fetchone()
    if existing:
        conn.close()
        return False, "Email already registered."

    salt = secrets.token_hex(16)
    password_hash = hash_password(password, salt)

    cur.execute("""
        INSERT INTO doctors (full_name, email, password_hash, salt, created_at)
        VALUES (?, ?, ?, ?, ?)
    """, (full_name, email, password_hash, salt, datetime.utcnow().isoformat()))

    conn.commit()
    conn.close()
    return True, "Registration successful."


def login_doctor(email: str, password: str):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("SELECT * FROM doctors WHERE email = ?", (email,))
    doctor = cur.fetchone()
    conn.close()

    if not doctor:
        return False, "Doctor not found.", None

    entered_hash = hash_password(password, doctor["salt"])
    if entered_hash != doctor["password_hash"]:
        return False, "Invalid password.", None

    doctor_data = {
        "id": doctor["id"],
        "full_name": doctor["full_name"],
        "email": doctor["email"]
    }
    return True, "Login successful.", doctor_data


def create_patient(patient_code: str, full_name: str, age: int, gender: str):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("SELECT id FROM patients WHERE patient_code = ?", (patient_code,))
    existing = cur.fetchone()
    if existing:
        conn.close()
        return False, "Patient code already exists."

    cur.execute("""
        INSERT INTO patients (patient_code, full_name, age, gender, created_at)
        VALUES (?, ?, ?, ?, ?)
    """, (patient_code, full_name, age, gender, datetime.utcnow().isoformat()))

    conn.commit()
    conn.close()
    return True, "Patient created successfully."


def search_patients(query: str):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT * FROM patients
        WHERE patient_code LIKE ? OR full_name LIKE ?
        ORDER BY full_name ASC
    """, (f"%{query}%", f"%{query}%"))

    rows = cur.fetchall()
    conn.close()
    return rows


def get_patient_by_code(patient_code: str):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("SELECT * FROM patients WHERE patient_code = ?", (patient_code,))
    patient = cur.fetchone()
    conn.close()
    return patient


def save_report(doctor_id: int, patient_id: int, prediction: str, confidence: float, recommendation: str):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO reports (doctor_id, patient_id, prediction, confidence, recommendation, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        doctor_id,
        patient_id,
        prediction,
        confidence,
        recommendation,
        datetime.utcnow().isoformat()
    ))

    conn.commit()
    conn.close()


def get_reports_for_patient(patient_id: int):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT r.*, d.full_name AS doctor_name
        FROM reports r
        JOIN doctors d ON r.doctor_id = d.id
        WHERE r.patient_id = ?
        ORDER BY r.created_at DESC
    """, (patient_id,))

    rows = cur.fetchall()
    conn.close()
    return rows