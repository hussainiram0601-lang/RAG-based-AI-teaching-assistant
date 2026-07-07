import pandas as pd 
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np 
import joblib 
import requests


def create_embedding(text_list):
    # https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })

    embedding = r.json()["embeddings"] 
    return embedding

def inference(prompt ):
     # https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "deepseek-r1",
        "prompt": prompt
        "stream": False
    })
    response = r.json()
    print(response)


df = joblib.load('embeddings.joblib')


incoming_query = input("Ask a Question: ")
question_embedding = create_embedding([incoming_query])[0] 

# Find similarities of question_embedding with other embeddings
# print(np.vstack(df['embedding'].values))
# print(np.vstack(df['embedding']).shape)
similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
print(similarities)
top_results = 5
max_indx = similarities.argsort()[::-1][0:top_results]
print(max_indx)
new_df = df.loc[max_indx] 
print(new_df[["title", "number", "text"]])
prompt = f'''I am teaching web development using Sigma web development course .
Here are video chunks containing video title, video number, start time in second,end time in seconds, the text at that :

{new_df[["title", "number",  "start", "end","text"]].to_json( )}
.......................................
"{incoming_query}"
User asked this question related to the video chunks, you have to answer where and how much
content is taught where (in which video and at what timestamp) and guid the user to go to that
particular video . if user asks unrelated question, tell him that you can only answer questions related to the course
 '''
for index, item in new_df.iterrows():
    print(index, item["title"], item["number"], item["text"])