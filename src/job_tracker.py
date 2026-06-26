import json
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

FILE = "students.json"

# ---------------- LOAD DATA ----------------
def load_data():
    if os.path.exists(FILE):
        with open(FILE, "r") as f:
            return json.load(f)
    return []

# ---------------- SAVE DATA ----------------
def save_data(data):
    with open(FILE, "w") as f:
        json.dump(data, f, indent=4)

# ---------------- ADD STUDENT ----------------
def add_student(data):
    name = input("Name: ")
    study = int(input("Study hours (1-10): "))
    attendance = int(input("Attendance (0-100): "))
    marks = int(input("Marks: "))

    data.append({
        "name": name,
        "study": study,
        "attendance": attendance,
        "marks": marks
    })

    save_data(data)
    print("Student added successfully!")

# ---------------- VIEW STUDENTS ----------------
def view_students(data):
    if not data:
        print("No students found.")
        return

    for s in data:
        print(s)

# ---------------- ANALYTICS ----------------
def analytics(data):
    if not data:
        print("No data available.")
        return

    df = pd.DataFrame(data)

    print("\n===== ANALYTICS =====")
    print("Average Marks:", df["marks"].mean())
    print("Max Marks:", df["marks"].max())
    print("Min Marks:", df["marks"].min())

    top = df.loc[df["marks"].idxmax()]
    print("Top Student:", top["name"])

# ---------------- ML MODEL ----------------
def ml_predict(data):
    if len(data) < 5:
        print("Need at least 5 students for ML training.")
        return

    df = pd.DataFrame(data)

    # Create label (simple logic)
    df["result"] = df["marks"].apply(lambda x: 1 if x >= 50 else 0)

    X = df[["study", "attendance", "marks"]]
    y = df["result"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = DecisionTreeClassifier()
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)

    print("\nModel Accuracy:", round(acc * 100, 2), "%")

    print("\nEnter student details for prediction:")
    study = int(input("Study hours: "))
    attendance = int(input("Attendance: "))
    marks = int(input("Marks: "))

    result = model.predict([[study, attendance, marks]])

    if result[0] == 1:
        print("Prediction: PASS / GOOD PERFORMANCE")
    else:
        print("Prediction: FAIL / NEED IMPROVEMENT")

# ---------------- MENU ----------------
def menu():
    data = load_data()

    while True:
        print("\n===== SMART STUDENT ANALYTICS SYSTEM =====")
        print("1. Add Student")
        print("2. View Students")
        print("3. Analytics")
        print("4. ML Prediction")
        print("5. Exit")

        choice = input("Enter choice: ")

        if choice == "1":
            add_student(data)
        elif choice == "2":
            view_students(data)
        elif choice == "3":
            analytics(data)
        elif choice == "4":
            ml_predict(data)
        elif choice == "5":
            break
        else:
            print("Invalid choice!")

menu()