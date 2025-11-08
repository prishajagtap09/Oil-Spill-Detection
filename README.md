# OilSpillDetection

## Setup

1. Create a Python environment and install dependencies:

```bash
python -m venv venv
# on Windows:
venv\Scripts\activate
# on macOS / Linux:
source venv/bin/activate
pip install -r requirements.txt
Prepare your dataset:

Put images in data/raw/

Put corresponding masks (same filenames) in data/annotations/ (PNG recommended)

Train:

python src/main.py --mode train


Inference:

python src/main.py --mode inference --image data/samples/example.jpg --model models/checkpoints/best_epoch_0.pth


Streamlit demo:

streamlit run src/app.py