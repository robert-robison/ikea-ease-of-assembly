from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "Train and Test data"
TRAIN_CSV = DATA_DIR / "ikea_train.csv"
TEST_CSV = DATA_DIR / "ikea_test.csv"
RESULTS_DIR = ROOT / "exp" / "results"
SUBMISSION_DIR = ROOT / "submission"
STATIC_DIR = ROOT / "static"
TEST_SHAP_CSV = RESULTS_DIR / "ikea_test_with_shap.csv"
TEST_IMAGE_CSV = RESULTS_DIR / "test_image_urls.csv"
MODEL_PATH = RESULTS_DIR / "full_engineered_d8.cbm"
