import os
import random

import numpy as np
import torch

SEEDS = [42, 100, 2026, 777, 999]
DATA_PATH = os.getenv("DATA_PATH", "data/creditcard.csv")
MODEL_DIR = os.getenv("MODEL_DIR", "artifacts")

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)