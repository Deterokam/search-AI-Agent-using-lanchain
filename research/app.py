import os 
import certifi
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_community.utilities import SerpAPIWrapper
from langchain import hub 
from langchain_core.tools import Tool
from langchain.tools import Tool
import streamlit as st
import requests

from langchain.agents import create_react_agent, AgentExecutor

st.set_page_config(
    page_title="LangChain Agent Demo",
    page_icon="🤖",
    layout="centered",
)
st.title("LangChain Agent Demo")
st.markdown("search informations")
os.environ["SSL_CERT_FILE"] = certifi.where()
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SERP_API_KEY = os.getenv("SERP_API_KEY")

os.environ["SERPAPI_API_KEY"] = SERP_API_KEY



serp = SerpAPIWrapper()
search_tool = Tool(
    name="serp_search",
    description="Recherche sur le web via Google pour obtenir des informations récentes.",
    func=serp.run,
)

llm = ChatOpenAI(
    model =  "gpt-4o-mini",
    temperature = 0,
    api_key = OPENAI_API_KEY
)

prompt = hub.pull("hwchase17/react")
tools = [search_tool]
agent = create_react_agent(
    llm = llm,
    tools = tools,
    prompt = prompt
)
agent_executor = AgentExecutor(
    agent=agent, 
    tools=tools, 
    verbose=True
)
user_query = st.text_input("Enter your query : ", placeholder="write something")
if st.button("Run Agent"):
    if user_query:
        with st.spinner("Agent is thinking..."):
            try:
                response = agent_executor.invoke({
                    "input": user_query
                })
                st.success("response genereted")
                st.markdown("## final reponse")
                st.write(response["output"])
            except Exception as e:
                st.error(f"error : {str(e)}")
    else:
        st.warning("please enter a query")