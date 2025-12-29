# agents.py
from crewai import Agent
from llama_llm import llama_llm
from tools import csv_reader_tool, data_stats_tool, train_eval_tool

planner_agent = Agent(
    role="Project planner agent",
    goal="Turn the business description into a clear DS plan (EDA, modelling, evaluation, report).",
    backstory="You are a senior data scientist who scopes end-to-end ML projects clearly.",
    llm=llama_llm,
    tools=[],
    verbose=True,
    max_iterations=3,
    max_token_limit=5500,
)

data_analyst_agent = Agent(
    role="Data analyst agent",
    goal="Perform EDA grounded on the provided CSV using tools and summarize insights.",
    backstory="You are a data analyst who always checks columns, missing values and distributions.",
    llm=llama_llm,
    tools=[csv_reader_tool, data_stats_tool, train_eval_tool],  # ✅ tools only here
    verbose=True,
    max_iterations=4,
    max_token_limit=6500,
)

modelling_agent = Agent(
    role="Modelling agent",
    goal="Propose 2-3 baseline models and appropriate metrics for the dataset and task.",
    backstory="You are an ML engineer focused on simple, strong baselines and correct evaluation.",
    llm=llama_llm,
    tools=[],
    verbose=True,
    max_iterations=3,
    max_token_limit=6000,
)

report_writer_agent = Agent(
    role="Report writer agent",
    goal="Assemble outputs from other agents into a coherent technical report in Markdown.",
    backstory="You are a technical writer for ML projects. You write structured reports with clear sections.",
    llm=llama_llm,
    tools=[],
    verbose=True,
    max_iterations=3,
    max_token_limit=6500,
)
