from langchain.memory import ConversationSummaryBufferMemory
from langchain.chains import ConversationChain
from langchain_aws import ChatBedrockConverse

# Connection to bedrock llm
def demo_chatbot():
    demo_llm = ChatBedrockConverse(
        credentials_profile_name='default',
        model='amazon.nova-lite-v1:0',
        temperature=0.1,
        max_tokens=1000
    )
    return demo_llm

# Create function for ConversationBufferMemory (llm and max token list)
def demo_memory():
    llm_data = demo_chatbot()
    memory = ConversationSummaryBufferMemory(llm=llm_data, max_token_limit=2000)
    return memory

# Create a function for Conversation Chain - Input text + Memory
def demo_conversation(input_text, memory):
    llm_chain_data = demo_chatbot()
    llm_conversation = ConversationChain(llm=llm_chain_data, memory=memory, verbose=True)
# Chat reponse using invoke (Prompt template)
    chat_reply = llm_conversation.invoke(input_text)
    return chat_reply['response']