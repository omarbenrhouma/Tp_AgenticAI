# crew_setup.py
from crewai import Crew, Process, Task
from agents import (
    planner_agent,
    data_analyst_agent,
    modelling_agent,
    report_writer_agent,
)

planner_task = Task(
    description=(
        "Business description: {topic}\n"
        "Dataset path: {csv_path}\n\n"
        "Create a detailed project plan with steps: EDA, modelling, evaluation, report.\n"
        "Be specific about what to look for in Iris-like classification datasets."
    ),
    agent=planner_agent,
    expected_output="A detailed DS plan as bullet points with clear sections.",
)

eda_task = Task(
    description=(
        "Using the plan from the planner, perform EDA on the CSV at {csv_path}.\n"
        "You MUST use the tools to read columns/sample and compute stats.\n"
        "Additionally, run TrainEvalTool once to produce baseline metrics (accuracy, macro-F1, confusion matrix).\n"
        "Write a structured EDA: overview, target, missing values, feature notes, baseline metrics, issues."
    ),
    agent=data_analyst_agent,
    expected_output="A structured EDA text grounded on tool outputs.",
    context=[planner_task],
)

modelling_task = Task(
    description=(
        "Based on the plan and EDA, propose 2-3 baseline ML models for this problem.\n"
        "Define the task type (classification/regression), propose metrics (accuracy, macro F1, etc.),\n"
        "and suggest a simple validation strategy."
    ),
    agent=modelling_agent,
    expected_output="Baseline model proposals + metrics + evaluation protocol.",
    context=[planner_task, eda_task],
)

report_task = Task(
    description=(
        "Write the final technical report in Markdown.\n"
        "Include sections: Introduction, EDA, Baseline Models, Evaluation Plan, Discussion/Limitations.\n"
        "Use the outputs from planner, EDA and modelling tasks. Keep it concise and coherent."
    ),
    agent=report_writer_agent,
    expected_output="A complete Markdown report as a single string.",
    context=[planner_task, eda_task, modelling_task],
)

ds_crew = Crew(
    agents=[planner_agent, data_analyst_agent, modelling_agent, report_writer_agent],
    tasks=[planner_task, eda_task, modelling_task, report_task],
    process=Process.sequential,
    verbose=True,
)
