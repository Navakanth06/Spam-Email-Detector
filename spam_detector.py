import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

# Load dataset
df = pd.read_csv("spam_data.csv")

# Convert text into numbers
vectorizer = CountVectorizer()

X = vectorizer.fit_transform(df["message"])


y = df["label"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


model = MultinomialNB()


model.fit(X_train, y_train)


y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy :", accuracy)

print("\nConfusion Matrix:")
print(cm)

print("\nPrecision :", precision)
print("Recall :", recall)
print("F1 Score :", f1)


results = pd.DataFrame({
    "Actual_Label": y_test,
    "Predicted_Label": y_pred
})

results.to_csv("spam_predictions.csv", index=False)

print("\nPredictions saved successfully!")


new_message = ["Congratulations! You won a free gift"]

new_message_vector = vectorizer.transform(new_message)

prediction = model.predict(new_message_vector)

print("\nNew Message Prediction:", prediction)

if prediction[0] == 1:
    print("Spam")
else:
    print("Not Spam")