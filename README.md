# C3 Pneumonia Detection System

This project is a Flask-based web application that detects pneumonia from chest X-ray images using a trained TensorFlow model. It also includes an optional visualization mode that highlights the suspected infected region on the X-ray.

## Project Structure

```text
C3/
|-- Source code/
|   |-- app.py
|   |-- requirements.txt
|   |-- pneumonia_model.h5
|   |-- static/
|   |-- templates/
|   `-- uploads/
|-- dataset/
|   |-- train/
|   `-- test/
|-- train_model.py
|-- dataset_check.py
`-- README.md
```

## Features

- Upload a chest X-ray image from the browser
- Predict whether the X-ray is `Normal` or `Pneumonia`
- Show prediction confidence
- Generate a marked image showing the suspected infection area

## Requirements

- Python 3.10 recommended
- `pip`
- Internet connection for first-time package installation

## Installation

1. Open a terminal in the project folder:

```powershell
cd "C:\Users\rsdha\OneDrive\Desktop\C3"
```

2. Move into the application folder:

```powershell
cd "Source code"
```

3. Create a virtual environment:

```powershell
python -m venv venv
```

4. Activate the virtual environment:

```powershell
venv\Scripts\activate
```

5. Install the required packages:

```powershell
pip install -r requirements.txt
```

## Execution

Run the Flask application from inside the `Source code` folder:

```powershell
python app.py
```

When the server starts, open this URL in your browser:

```text
http://127.0.0.1:5000/
```

## How to Use

1. Open the web page in your browser.
2. Upload a chest X-ray image.
3. Click `Analyze Image` for prediction only.
4. Click `Analyze + Show Infection` to get the prediction and highlighted infection region.

## API Endpoints

- `GET /`  
  Loads the main web page.

- `POST /predict`  
  Returns:
  - prediction
  - confidence

- `POST /predict_with_circle`  
  Returns:
  - prediction
  - confidence
  - original image path
  - circled image path when pneumonia is detected

## Notes

- Run `app.py` only from the `Source code` folder. If you run it from the root folder, the model file path will not resolve correctly.
- Uploaded images are stored in `Source code/uploads/`.
- Generated highlighted images are stored in `Source code/static/`.
- The application starts in Flask debug mode by default.

## Dataset Check

To print the number of images available in each dataset folder:

```powershell
cd "C:\Users\rsdha\OneDrive\Desktop\C3"
python dataset_check.py
```

## Model Training

The project includes `train_model.py` for training a model with DenseNet121.

Run it from the project root:

```powershell
cd "C:\Users\rsdha\OneDrive\Desktop\C3"
python train_model.py
```

Important:

- The training script uses project-local dataset paths resolved from the script location.
- Expected dataset folders are `dataset/train` and `dataset/test` inside this project root.
- The training script saves the trained model as `pneumonia_densenet_model.h5`.

## Dependencies

Packages listed in `Source code/requirements.txt`:

- Flask
- TensorFlow
- NumPy
- opencv-python-headless
- matplotlib

## Troubleshooting

### `No module named ...`

Make sure the virtual environment is activated and run:

```powershell
pip install -r requirements.txt
```

### Model file not found

Make sure `pneumonia_model.h5` is present inside `Source code/` and run the app from that same folder.

### Port already in use

Stop the other process using port `5000`, or modify the `app.run(...)` line in `app.py`.

## Summary

For normal usage, the minimum steps are:

```powershell
cd "C:\Users\rsdha\OneDrive\Desktop\C3\Source code"
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
