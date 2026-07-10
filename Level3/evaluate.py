import pandas as pd

df=pd.read_csv('Level3/response.csv')

scores = pd.DataFrame({
    "Prompt": [
        "The future of education",
        "Machine learning helps",
        "Climate change can",
        "Once upon a time",
        "Python programming is",
        "The best city to visit"
    ],

    "Grammar":[7,8,6,7,8,7],
    "Relevance":[5,8,6,9,8,3],
    "Coherence":[3,6,4,6,5,2],
    "Creativity":[2,4,3,8,2,4],
    "Factual Accuracy":[2,3,1,7,5,5]
})

results=df.merge(scores,on="Prompt")

results.to_csv('Level3/results.csv',index=False)