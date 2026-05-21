from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
import cv2
import os
from tensorflow.keras.models import Model

app = Flask(__name__)

# ================= LOAD MODEL =================
model = tf.keras.models.load_model("pneumonia_model.h5")

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ================= IMAGE PREPROCESS =================
def preprocess_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# ================= GRAD-CAM =================
def generate_gradcam(model, img_array, layer_name="Conv_1"):
    grad_model = Model(
        inputs=model.input,
        outputs=[model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap)

    return heatmap.numpy()

# ================= DRAW RED CIRCLE =================
def draw_red_circle(image_path, heatmap, output_path, threshold=0.5):
    img = cv2.imread(image_path)
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))

    mask = heatmap_resized > threshold
    ys, xs = np.where(mask)

    if len(xs) == 0 or len(ys) == 0:
        cv2.imwrite(output_path, img)
        return

    center_x = int(xs.mean())
    center_y = int(ys.mean())

    cv2.circle(
        img,
        (center_x, center_y),
        radius=250,
        color=(0, 0, 255),
        thickness=3
    )

    cv2.imwrite(output_path, img)

# ================= ROUTES =================
@app.route("/")
def home():
    return render_template("index.html")

# -------- V1 BASE VERSION (LOCKED) --------
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["file"]
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    img = preprocess_image(file_path)
    prediction = model.predict(img)[0][0]

    if prediction > 0.5:
        result = "Pneumonia"
        confidence = prediction * 100
    else:
        result = "Normal"
        confidence = (1 - prediction) * 100

    return jsonify({
        "prediction": result,
        "confidence": round(float(confidence), 2)
    })

# -------- V2 ADDITIVE FEATURE --------
@app.route("/predict_with_circle", methods=["POST"])
def predict_with_circle():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["file"]
    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    img = preprocess_image(file_path)
    prediction = model.predict(img)[0][0]

    if prediction > 0.5:
        result = "Pneumonia"
        confidence = prediction * 100

        heatmap = generate_gradcam(model, img)
        circled_path = f"static/infection_circle_{file.filename}.jpg"
        draw_red_circle(file_path, heatmap, circled_path)

        return jsonify({
            "prediction": result,
            "confidence": round(float(confidence), 2),
            "original_image": file_path,
            "circled_image": circled_path
        })
    else:
        result = "Normal"
        confidence = (1 - prediction) * 100

        return jsonify({
            "prediction": result,
            "confidence": round(float(confidence), 2),
            "original_image": file_path
        })

if __name__ == "__main__":
    app.run(debug=True)
