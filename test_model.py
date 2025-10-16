import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load artifacts
model = tf.keras.models.load_model("artifacts/ticket_lstm.h5")
tokenizer = pickle.load(open("artifacts/tokenizer.pkl", "rb"))
le = pickle.load(open("artifacts/label_encoder.pkl", "rb"))

MAX_LEN = 80

def predict_ticket(text):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post")
    pred = model.predict(padded)
    label = le.classes_[pred.argmax()]
    return label

while True:
    user_input = input("Enter a ticket (or 'q' to quit): ")
    if user_input.lower() == 'q':
        break
    print("Predicted Queue:", predict_ticket(user_input))