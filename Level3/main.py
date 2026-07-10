import pandas as pd
from transformers import pipeline

generator=pipeline(
    "text-generation",
    model="gpt2"
)

prompts = [
    "The future of education is",
    "Machine learning helps",
    "Climate change can",
    "Once upon a time",
    "Python programming is",
    "The best city to visit is"
]

outputs=[]

for _ in prompts:
    result=generator(_,max_length=60)[0]['generated_text']

    outputs.append({
        "Prompt":_,
        "Response":result
    })

df=pd.DataFrame(outputs)

df.to_csv('Level3/response.csv',index=False)