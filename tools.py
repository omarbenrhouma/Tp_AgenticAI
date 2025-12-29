# tools.py
from __future__ import annotations

from typing import Type, Any, Dict
from pydantic import BaseModel, Field
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from crewai.tools import BaseTool


class CSVReaderInput(BaseModel):
    csv_path: str = Field(..., description="Path to the CSV file")
    n_rows: int = Field(5, description="Number of rows to preview")


class CSVReaderTool(BaseTool):
    name: str = "CSVReaderTool"
    description: str = "Read a CSV file and return columns and a preview of rows."
    args_schema: Type[BaseModel] = CSVReaderInput

    def _run(self, csv_path: str, n_rows: int = 5) -> Dict[str, Any]:
        df = pd.read_csv(csv_path)
        return {
            "shape": [int(df.shape[0]), int(df.shape[1])],
            "columns": list(df.columns),
            "head": df.head(n_rows).to_dict(orient="records"),
        }


class DataStatsInput(BaseModel):
    csv_path: str = Field(..., description="Path to the CSV file")


class DataStatsTool(BaseTool):
    name: str = "DataStatsTool"
    description: str = "Compute simple stats: missing values, cardinalities, numeric summary."
    args_schema: Type[BaseModel] = DataStatsInput

    def _run(self, csv_path: str) -> Dict[str, Any]:
        df = pd.read_csv(csv_path)

        missing = df.isna().sum().to_dict()
        cardinalities = {c: int(df[c].nunique(dropna=True)) for c in df.columns}

        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        numeric_summary = {}
        if numeric_cols:
            numeric_summary = df[numeric_cols].describe().round(4).to_dict()

        return {
            "missing_values": missing,
            "cardinalities": cardinalities,
            "numeric_columns": numeric_cols,
            "numeric_summary": numeric_summary,
        }


class TrainEvalInput(BaseModel):
    csv_path: str = Field(..., description="Path to the CSV file")
    test_size: float = Field(0.3, description="Test size")
    random_state: int = Field(42, description="Random seed")

class TrainEvalTool(BaseTool):
    name: str = "TrainEvalTool"
    description: str = "Train a simple baseline (LogReg) and report metrics (accuracy, macro-F1, confusion matrix)."
    args_schema: Type[BaseModel] = TrainEvalInput

    def _run(self, csv_path: str, test_size: float = 0.3, random_state: int = 42) -> Dict[str, Any]:
        df = pd.read_csv(csv_path)

        # Iris generated CSV: features are numeric, target column is 'target'
        X = df.drop(columns=["target", "target_name"], errors="ignore")
        y = df["target"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500)),
        ])

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        return {
            "accuracy": float(accuracy_score(y_test, preds)),
            "macro_f1": float(f1_score(y_test, preds, average="macro")),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
            "classification_report": classification_report(y_test, preds, output_dict=False),
        }

train_eval_tool = TrainEvalTool()

csv_reader_tool = CSVReaderTool()
data_stats_tool = DataStatsTool()
