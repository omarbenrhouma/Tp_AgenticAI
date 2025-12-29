# main.py
from pathlib import Path
from crew_setup import ds_crew

def main() -> None:
    topic = (
        "We want a simple model that classifies iris flowers into species "
        "based on sepal/petal measurements. Provide a short DS workflow."
    )
    csv_path = "data/iris.csv"

    result = ds_crew.kickoff(inputs={"topic": topic, "csv_path": csv_path})

    out = Path("report_final.md")
    out.write_text(str(result), encoding="utf-8")
    print(f"Wrote final report to {out.resolve()}")

if __name__ == "__main__":
    main()
