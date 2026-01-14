import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

from fastapi import FastAPI, Request
from pydantic import BaseModel
import tensorflow as tf
from transformers import AutoTokenizer, TFAutoModel

import tf_keras as keras
from tf_keras import layers, Model, Input, regularizers

import uvicorn

# === Konfigurasi ===
MAX_LEN = 64

app = FastAPI(title="Text Similarity API", version="1.0")

tokenizer = None
model = None

@app.on_event("startup")
async def load_model():
    global tokenizer, model
    SAVE_DIR = "saved_model_lstm_bert"
    
    print("🔄 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)
    
    print("🔄 Loading base model...")
    # Base model now uses the legacy Keras backend via the env var
    base_model = TFAutoModel.from_pretrained(SAVE_DIR)
    
    print("🔄 Building model architecture...")
    def build_model():
        input_ids = Input(shape=(MAX_LEN,), dtype=tf.int32, name="input_ids")
        attention_mask = Input(shape=(MAX_LEN,), dtype=tf.int32, name="attention_mask")
        token_type_ids = Input(shape=(MAX_LEN,), dtype=tf.int32, name="token_type_ids")

        # By using Input from tf_keras, base_model will receive the correct tensor type
        outputs = base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        sequence_output = outputs.last_hidden_state

        x = layers.LSTM(128, return_sequences=False, dropout=0.3)(sequence_output)
        x = layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x)
        x = layers.Dropout(0.4)(x)
        out = layers.Dense(1, activation='sigmoid')(x)

        model = Model(inputs=[input_ids, attention_mask, token_type_ids], outputs=out)
        
        # Use tf_keras optimizer for compatibility
        optimizer = keras.optimizers.Adam(learning_rate=2e-5, clipnorm=1.0)
        model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
        return model

    model = build_model()
    model.load_weights("NormalUTSModel.h5")
    print("✅ Model berhasil dimuat dan siap digunakan.")


# === Schema untuk request body ===
class PredictRequest(BaseModel):
    text1: str
    text2: str

# === Route Test ===
@app.get("/")
async def root():
    return {"message": "Hello World!"}

# === Route Predict ===
@app.post("/predict")
async def predict(request: PredictRequest):
    try:
        if tokenizer is None or model is None:
            return {"error": "Model belum siap"}
            
        text1 = request.text1
        text2 = request.text2

        if not text1 or not text2:
            return {"error": "Both text1 and text2 are required"}

        enc = tokenizer([text1], [text2], padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="tf")
        inputs = {
            "input_ids": tf.cast(enc["input_ids"], tf.int32),
            "attention_mask": tf.cast(enc["attention_mask"], tf.int32),
            "token_type_ids": tf.cast(enc.get("token_type_ids", tf.zeros_like(enc["input_ids"])), tf.int32)
        }

        score = float(model.predict(inputs, verbose=0)[0][0])
        label = "✅ Similar" if score > 0.5 else "❌ Not Similar"

        return {
            "similarity_score": round(score, 4),
            "label": label
        }

    except Exception as e:
        return {"error": str(e)}