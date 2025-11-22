
# Bear Image Classification

This repository uses transfer learning on a vision model (FastAI) to classify bear images into three categories: **black**, **grizzly**, and **teddy**. It includes a small web demo powered by `gradio` for running inference with a pre-trained model.

**Quick overview:**
- **Purpose:** Fine-tune a vision model using transfer learning to recognize types of bears.
- **Demo:** `app.py` launches a Gradio interface for image classification.
- **Model artifact:** `model/model.pkl` (loaded by `app.py`).

**Repository Structure**
- `app.py`: Gradio demo that loads `model/model.pkl` and serves predictions.
- `requirements.txt`: Python packages required to run the demo and training utilities.
- `examples/`: Example images used by the Gradio demo.
- `images/`: Training dataset organized into subfolders (`black/`, `grizzly/`, `teddy/`).
- `model/`: Trained model artifacts (e.g. `model.pkl`).
- `notebooks/model.ipynb`: Jupyter notebook with the training workflow using FastAI.

**Requirements**
- Python 3.8+ recommended
- Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

**Run the demo (local)**

```powershell
python app.py
```

This will launch a Gradio interface (a local web UI) where you can upload images or use the provided examples to get predictions. The app uses `fastai.load_learner` to load `model/model.pkl` and returns class probabilities for `black`, `grizzly`, and `teddy`.

**Training / Transfer Learning**
- The training workflow is implemented in `notebooks/model.ipynb`. It uses FastAI's transfer learning utilities (e.g., `cnn_learner`) to fine-tune a pretrained vision model on the dataset stored in the `images/` directory.
- Typical training steps (in the notebook):
	1. Prepare a `DataLoaders` from `images/` directory (one folder per class).
	2. Create a `cnn_learner` with a backbone (e.g., `resnet34`) and a suitable loss/metric.
	3. Fine-tune the model with `learn.fine_tune` or `learn.fit_one_cycle`.
	4. Export the trained learner with `learn.export('model/model.pkl')` (this is the file used by the demo).

**Notes & Tips**
- If `app.py` fails to find `model/model.pkl`, ensure the file exists at `model/model.pkl` and that the Python process has read permission.
- To update the model, retrain using the notebook and overwrite `model/model.pkl`.
- The `examples/` images are small and handy for quick testing of the demo.

**Acknowledgements**
- Built with FastAI and Gradio.

**License**
- Check the project root for licensing; adjust as appropriate for your use.

