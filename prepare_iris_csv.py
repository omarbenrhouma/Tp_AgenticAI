# prepare_iris_csv.py
from pathlib import Path
from sklearn.datasets import load_iris
import pandas as pd

def main() -> None:
    iris = load_iris(as_frame=True)
    df = iris.frame  # inclut les features + target
    # Optionnel: rendre la target lisible
    df["target_name"] = df["target"].map(dict(enumerate(iris.target_names)))

    out = Path("data")
    out.mkdir(exist_ok=True)
    csv_path = out / "iris.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"Wrote {csv_path.resolve()} with shape={df.shape}")

if __name__ == "__main__":
    main()
