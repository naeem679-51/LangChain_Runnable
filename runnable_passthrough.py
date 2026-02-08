from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough

llm = HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    task='text-generation' 
    )

prompt1 = PromptTemplate(
    template='write a joke about {topic}',
    input_variables=['topic']
)

model = ChatHuggingFace(llm=llm)

parser = StrOutputParser()

prompt2 = PromptTemplate(
    template='Explain the following joke {text}',
    input_variables=['text']
)

joke_gen_chain = RunnableSequence(prompt1, model , parser)


parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'Explanation': RunnableSequence(prompt2, model , parser)
})
chain = RunnableSequence(joke_gen_chain,parallel_chain)

result = chain.invoke({'topic':'UFC'})

print(result)
