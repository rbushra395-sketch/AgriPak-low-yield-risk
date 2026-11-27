"""Create a reproducible stratified 80/20 train-test split."""
from sklearn.model_selection import train_test_split

from load_clean import load_and_clean
from paths import DATA_DIR, TARGET, TRAIN_FILE, TEST_FILE

RANDOM_SEED = 42

df = load_and_clean()
train, test = train_test_split(
    df, test_size=0.2, stratify=df[TARGET], random_state=RANDOM_SEED
)
DATA_DIR.mkdir(exist_ok=True)
train.to_csv(TRAIN_FILE, index=False)
test.to_csv(TEST_FILE, index=False)
print("Train:", train.shape, "Test:", test.shape)
