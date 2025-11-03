from flask import Flask, request, render_template, redirect, url_for
import os
from werkzeug.utils import secure_filename
from utils import preprocess_image_cv
import numpy as np
from tensorflow.keras.models import load_model

UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}
MODEL_PATH = 'model/model.h5'

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model at startup
model = load_model(MODEL_PATH)

# Load class indices
mapping_path = os.path.join(os.path.dirname(MODEL_PATH), 'class_indices.npy')
if os.path.exists(mapping_path):
    class_indices = np.load(mapping_path, allow_pickle=True).item()
else:
    class_indices = {i: f'class_{i}' for i in range(model.output_shape[-1])}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return redirect(url_for('index'))
    file = request.files['image']
    if file.filename == '':
        return redirect(url_for('index'))
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        img = preprocess_image_cv(file_path)
        preds = model.predict(img)
        top_idx = int(np.argmax(preds[0]))
        confidence = float(np.max(preds[0]))

        idx_to_class = (
            {v: k for k, v in class_indices.items()}
            if isinstance(class_indices, dict) and not all(isinstance(k, int) for k in class_indices.keys())
            else {int(k): v for k, v in class_indices.items()}
        )
        label = idx_to_class.get(top_idx, f'class_{top_idx}')

        return render_template('result.html', filename=filename, label=label, confidence=f'{confidence:.3f}')
    return redirect(url_for('index'))


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return redirect(url_for('static', filename=f'uploads/{filename}'), code=301)


if __name__ == '__main__':
    app.run(debug=True)
