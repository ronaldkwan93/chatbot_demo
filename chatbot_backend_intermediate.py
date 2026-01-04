from langchain.memory import ConversationSummaryBufferMemory
# from langchain.chains import ConversationChains
from langchain_aws import ChatBedrockConverse

# Connection to bedrock llm
def demo_chatbot(messages):
    demo_llm = ChatBedrockConverse(
        credentials_profile_name='default',
        model='amazon.nova-lite-v1:0',
        temperature=0.1,
        max_tokens=1000
    )
    return demo_llm.invoke(messages)

# Test out LLM with invoke method

messages = [
    {
        'role': 'user',
        'content': [{"text":"What is an LLM"}],
    }
]
response = demo_chatbot(messages)
print(response)