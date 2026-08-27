# Signal Atlas

Signal Atlas is a traffic-sign classification project built with PyTorch and Flask. It uses a convolutional neural network trained for the 43 classes in the German Traffic Sign Recognition Benchmark (GTSRB).

The included web app loads the trained model, scans images in `input_images/`, and displays the predicted sign and confidence scores in the browser.

## Features

- Classify traffic-sign images with the bundled CNN model.
- Show the top three predictions and confidence percentages.
- Use CPU automatically, or CUDA when a compatible GPU is available.
- Run predictions from either the web app or the command line.
- Train and evaluate the model using the included scripts when the dataset is available.

## Requirements

- Python 3.10 or newer
- Git (only needed to clone or publish the project)
- A CPU is sufficient for inference. A CUDA-enabled PyTorch installation is optional for GPU use.

## Setup on Windows

Open PowerShell in the project directory and run:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in PowerShell as your user:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate the environment again.

## Run the web app

1. Make sure the virtual environment is active.
2. Put one or more `.jpg`, `.jpeg`, `.png`, `.bmp`, or `.ppm` files in `input_images/`.
3. Start Flask:

```powershell
python app.py
```

4. Open http://127.0.0.1:5000 in a browser.
5. Select **Refresh predictions** after adding or replacing images.

The pre-trained weights are expected at `serialized_data/model.pt`, and the class labels are read from `DataProfiling/label_names.json`.

## Run one command-line prediction

```powershell
python predict.py input_images\your-image.jpg
```

The command prints the predicted class, traffic-sign label, and confidence.

## Train the model

Training requires the GTSRB data in this layout:

```text
data/
├── train.csv
├── test.csv
└── ... image files referenced by the CSV files
```

The CSV files must contain the label in column 7 and the image path in column 8, as expected by `DatasetLoader.py`.

After placing the data in `data/`, create the serialized data loaders:

```powershell
python DataPreparation.py
```

Then train the CNN:

```powershell
python train.py
```

The trained weights are written to `serialized_data/model.pt`.

To evaluate the saved model against the prepared test loader:

```powershell
python evaluate.py
```

## Project structure

| Path | Purpose |
| --- | --- |
| `app.py` | Flask web application and prediction API |
| `templates/index.html` | Web interface |
| `predict.py` | Single-image command-line prediction |
| `model.py` | CNN architecture |
| `DataPreparation.py` | Builds serialized data loaders from GTSRB data |
| `DatasetLoader.py` | Dataset and image loading logic |
| `train.py` | Model training |
| `evaluate.py` | Model evaluation |
| `serialized_data/model.pt` | Bundled trained weights |
| `DataProfiling/label_names.json` | Traffic-sign class labels |
| `input_images/` | Images scanned by the web app |

## Troubleshooting

- **Model file not found:** verify that `serialized_data/model.pt` exists.
- **No images are shown:** check that the files are inside `input_images/` and use a supported extension.
- **Import errors:** activate the virtual environment and run `pip install -r requirements.txt` again.
- **CUDA errors:** install the CPU version of PyTorch, or install a PyTorch build compatible with the installed NVIDIA driver.

## Data and model notes

The application uses the GTSRB dataset format and a model trained for 43 traffic-sign classes. Dataset files are not included in this repository; obtain them from an authorized source and follow its terms of use before training.




