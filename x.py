import os
from crewai import Agent, Task, Crew, Process
from crewai_tools import ScrapeWebsiteTool, SerperDevTool
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# --- 1. Define the Tools ---
# You need a search tool to find news and a web scraping tool to get the content.
search_tool = SerperDevTool()
scrape_tool = ScrapeWebsiteTool()

# --- 2. Define the Agents ---
# Each agent has a specific role and set of tools.
# We'll use a local LLM for this example.
# Make sure your OPENAI_API_KEY is in your .env file
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

# Agent 1: The Researcher
researcher = Agent(
    role='Tech News Researcher',
    goal='Find the latest and most impactful tech news headlines and articles.',
    backstory=(
        "You are an expert at finding cutting-edge technology news from reliable sources."
        "You are meticulous and efficient, always finding the most relevant information."
    ),
    tools=[search_tool, scrape_tool],
    llm=llm,
    verbose=True,
    allow_delegation=False
)

# Agent 2: The Analyst
analyst = Agent(
    role='Tech News Analyst',
    goal='Analyze and summarize tech news to provide concise key insights.',
    backstory=(
        "You are an experienced analyst who can quickly read through articles, "
        "identify the most important details, and summarize them clearly and concisely."
    ),
    llm=llm,
    verbose=True,
    allow_delegation=False
)

# Agent 3: The Writer
writer = Agent(
    role='Tech News Writer',
    goal='Write a clear, professional, and well-structured summary of the tech news.',
    backstory=(
        "You are a skilled technical writer known for producing high-quality, easy-to-read content. "
        "Your summaries are informative and engaging."
    ),
    llm=llm,
    verbose=True,
    allow_delegation=False
)

# --- 3. Define the Tasks ---
# Each task has a description, an agent assigned to it, and an expected output.
# The `task.output` of one task will be used as input for the next.
task1 = Task(
    description='Search the web for the top 5 recent tech news stories.',
    expected_output='A list of 5 URLs to recent and relevant tech news articles.',
    agent=researcher,
)

task2 = Task(
    description='Analyze the articles from the provided URLs and identify the key takeaways from each.',
    expected_output='A concise, bullet-point list of key findings from each of the 5 articles.',
    agent=analyst,
)

task3 = Task(
    description='Write a final summary report based on the key findings provided by the analyst.',
    expected_output='A professional and well-structured final report summarizing the 5 most important tech news stories of the day.',
    agent=writer,
    output_file='tech_news_summary.md'
)

# --- 4. Instantiate the Crew ---
# The crew orchestrates the agents and tasks.
tech_crew = Crew(
    agents=[researcher, analyst, writer],
    tasks=[task1, task2, task3],
    process=Process.sequential,  # Tasks are executed in the order they are defined.
    verbose=True  # Provides detailed logs of the crew's execution.
)

# --- 5. Run the Crew ---
print("### Starting the Tech News Analysis Crew...")
result = tech_crew.kickoff()

print("\n\n########################")
print("## Final Report ##")
print("########################")
print(result)