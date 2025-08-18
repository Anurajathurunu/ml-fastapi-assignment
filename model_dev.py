# model_dev.py
import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# 1. Load and split the data
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Train the model
model = LogisticRegression(max_iter=200) # Use a simple model [cite: 33, 127]
model.fit(X_train, y_train)

# Evaluate the model (optional but good practice)
score = model.score(X_test, y_test)
print(f"Model accuracy on test set: {score:.2f}")

# 3. Save the model
joblib.dump(model, 'model.pkl') # Save the trained model [cite: 38]
print("Model saved to 'model.pkl'")