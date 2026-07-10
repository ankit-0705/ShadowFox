import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

df=pd.read_csv('Level3/results.csv')

average_scores=df.iloc[:,2:].mean()


plt.figure(figsize=(8,5))

average_scores.plot(kind="bar",
                    color="skyblue",
                    edgecolor="black")

plt.title("Average Evaluation Scores of GPT-2")

plt.ylabel("Average Score")

plt.xticks(rotation=30)

plt.grid(axis="y")

plt.show()


plt.figure(figsize=(8,4))

sns.heatmap(
    df.iloc[:,2:],
    annot=True,
    cmap="YlGnBu",
    linewidths=.5
)

plt.title("Evaluation Scores Across Prompts")

plt.show()


labels = average_scores.index

values = average_scores.values

angles = np.linspace(
    0,
    2*np.pi,
    len(labels),
    endpoint=False
)

values = np.concatenate((values,[values[0]]))
angles = np.concatenate((angles,[angles[0]]))

fig = plt.figure(figsize=(6,6))

ax = plt.subplot(111, polar=True)

ax.plot(angles,values)

ax.fill(angles,values,alpha=.25)

ax.set_xticks(angles[:-1])

ax.set_xticklabels(labels)

plt.show()


df["Average Score"] = (
    df[
        [
            "Grammar",
            "Relevance",
            "Coherence",
            "Creativity",
            "Factual Accuracy"
        ]
    ].mean(axis=1)
)

plt.figure(figsize=(10,5))

sns.barplot(
    data=df,
    x="Prompt",
    y="Average Score",
    palette="viridis"
)

plt.xticks(rotation=30)

plt.show()

corr = df.iloc[:,2:7].corr()

plt.figure(figsize=(6,5))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.title("Correlation Between Evaluation Metrics")

plt.show()