import os.path

import pydantic
import streamlit as st
import pandas as pd
import numpy as np

st.title("Chatbot")

prompt=st.chat_input("Say something")

import os, getpass
import wget
from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import Chroma
import chromadb
from ibm_watsonx_ai.foundation_models.utils import get_embedding_model_specs
from langchain_ibm import WatsonxEmbeddings
from ibm_watsonx_ai.foundation_models.utils.enums import EmbeddingTypes
from ibm_watsonx_ai.foundation_models.utils.enums import ModelTypes
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from ibm_watsonx_ai.foundation_models.utils.enums import DecodingMethods
from langchain_ibm import WatsonxLLM
from langchain.chains import RetrievalQA
from pydantic import SecretStr
from langchain.vectorstores import Chroma
from langchain_community.vectorstores import Chroma
from langchain.embeddings import FakeEmbeddings
from langchain.docstore.document import Document

if "message" not in st.session_state:
    st.session_state.message = []
    st.session_state.reply = []

if prompt:
    st.session_state.message.append(prompt)

if "reply" not in st.session_state:
    st.session_state.reply = []


#if prompt=="Hey" or prompt=="hey" or prompt=="hello" or prompt=="Hello" or prompt=="Hi" or prompt=="hi":
#    st.session_state.reply.append("Hello")

#if prompt=="How are you" or prompt=="how are you":
#    st.session_state.reply.append("I am fine. How are you")



#uploaded_file=st.sidebar.file_uploader('Choose a file')
#save_button=st.sidebar.button("Save")
#if save_button==True:
#    if uploaded_file is not None:
#        with open(os.path.join("./File",uploaded_file.name),mode="wb") as f:
#            f.write(uploaded_file.getbuffer())

#        st.success("File saved")





credentials = {
    "url": "https://us-south.ml.cloud.ibm.com",
    #"apikey": getpass.getpass("Please enter your WML api key (hit enter): ")
    #"apikey": "29ffd43e-f3a7-4ace-ad15-3b175b1303be"
    "apikey":"peTQ_muAqppliSnktMBQr7BAki2ARO0mV98H49l8xKle"

}

#try:
#   project_id = os.environ["PROJECT_ID"]
#except KeyError:
    #project_id = input("Please enter your project_id (hit enter): ")
#project_id = "33811020-1909-415d-ad94-ba457016bcab"
#project_id = "9e4440d8-871c-4669-a3fd-c75c98f6cda1"
project_id = "e2367ac3-e5b3-43c8-aa30-2d4850c72b19"


filename = "state_of_the_union.txt"
url1 = 'https://raw.github.com/IBM/watson-machine-learning-samples/master/cloud/data/foundation_models/state_of_the_union.txt'

if not os.path.isfile(filename):
    wget.download(url1, out=filename)

loader = TextLoader(filename,encoding='utf-8')
documents = loader.load()
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
texts = text_splitter.split_documents(documents)

get_embedding_model_specs(credentials.get('url'))
print(project_id)
print(credentials["url"])
print(credentials["apikey"])

embeddings = WatsonxEmbeddings(
    model_id=EmbeddingTypes.IBM_SLATE_30M_ENG.value,
    url=credentials["url"],
    apikey=credentials["apikey"],
    project_id=project_id
    )
docsearch = Chroma.from_documents(texts, embeddings)


#model_id = ModelTypes.GRANITE_13B_CHAT_V2
model_id="meta-llama/llama-3-3-70b-instruct"
parameters = {
    GenParams.DECODING_METHOD: DecodingMethods.GREEDY,
    GenParams.MIN_NEW_TOKENS: 1,
    GenParams.MAX_NEW_TOKENS: 100,
    GenParams.STOP_SEQUENCES: ["<|endoftext|>"]
}

watsonx_granite = WatsonxLLM(
    model_id=model_id,
    url=credentials.get("url"),
    apikey=credentials.get("apikey"),
    project_id=project_id,
    params=parameters
)

qa = RetrievalQA.from_chain_type(llm=watsonx_granite, chain_type="stuff", retriever=docsearch.as_retriever())

result=qa.invoke({"query":prompt})
print(result)

st.session_state.reply.append(result["result"])
st.write(result["result"])

for i in range(len(st.session_state.message)):
    with st.chat_message("user"):
        st.markdown(st.session_state.message[i])

    with st.chat_message("assistant"):
        st.markdown(st.session_state.reply[i])