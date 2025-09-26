from langchain_community.document_loaders import JSONLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain.prompts.chat import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain.chains import LLMChain

def create_db_from_json(file_path, embeddings):

    # Define the metadata extraction function
    def metadata_func(record: dict, metadata: dict) -> dict:
        key, value = record
        metadata["key"] = key
        return metadata

    # Initialize the JSONLoader
    loader = JSONLoader(
        file_path=file_path,
        jq_schema='.[]',
        content_key=None,  # Not needed as we handle content in metadata_func
        #metadata_func=metadata_func
    )

    # Load and split the documents
    docs = loader.load()

    # Create a FAISS index from the documents
    db = FAISS.from_documents(docs, embeddings)
    return db



def get_response_from_query(db, question, k=4):
    """
    gpt-3.5-turbo can handle up to 4097 tokens. Setting the chunksize to 1000 and k to 4 maximizes
    the number of tokens to analyze.
    """

    docs = db.similarity_search(question, k=k)
    docs_page_content = " ".join([d.page_content for d in docs])

    chat = ChatOpenAI(model_name="gpt-3.5-turbo-1106", temperature=0, model_kwargs={"seed": 235, "top_p": 0.01}) #gpt-4-0613 #gpt-3.5-turbo-1106 model_kwargs={"seed": 235, "top_p": 0.01}
    
    template = '''In your responses, please adhere strictly to the information contained within the provided documents: {docs}. The provided document is the summary of the NKB integration survey.
    Your responses should be informative, well-structured, and include all relevant data such as numbers and percentages directly related to the query. 
    Aim for a response length at least 300 to ensure thorough coverage of the topic. 
    Always include percentages and absolute values when referencing the information. 
    While detailed analysis is encouraged, avoid extrapolating beyond the provided data. 
    Present your findings in Markdown format for clarity and consistency.'''


    
        #     You are a helpful assistant that that can answer questions about youtube videos 
        # based on the video's transcript: {docs}
        
        # Only use the factual information from the transcript to answer the question.
        
        # If you feel like you don't have enough information to answer the question, say "I don't know".
        
        # Your answers should be verbose and detailed.

    system_message_prompt = SystemMessagePromptTemplate.from_template(template)

    # Human question prompt
    human_template = "Answer the following question: {question}"
    human_message_prompt = HumanMessagePromptTemplate.from_template(human_template)

    chat_prompt = ChatPromptTemplate.from_messages(
        [system_message_prompt, human_message_prompt]
    )

    chain = LLMChain(llm=chat, prompt=chat_prompt)

    response = chain.run(question=question, docs=docs_page_content)
    response = response.replace("\n", "")
    return response, docs