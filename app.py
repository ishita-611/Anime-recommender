import pandas as pd
data=pd.read_csv("anime.csv")
data=data.drop(['members'],axis=1)
anime=data
anime['genre']=anime['genre'].fillna("Unknown")
anime['type']=anime['type'].fillna("missing")
anime['genre_clean'] = anime['genre'].str.lower().str.replace(' ', '')
categorical_cols=[col for col in anime.columns if anime[col].dtype in [object]]
categorical_cols = [col for col in categorical_cols if col != 'name']
categorical_cols=[col for col in categorical_cols if col != 'genre']
if 'name_clean' in categorical_cols:
    categorical_cols.remove('name_clean')
anime['cat'] = anime[categorical_cols].astype(str).agg(' '.join, axis=1)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
vectorizer=TfidfVectorizer(stop_words=['Unknown','missing'])
tfidf=vectorizer.fit_transform(anime['cat'])
cosine_sim=cosine_similarity(tfidf,tfidf)
from difflib import get_close_matches

def recommend(anime_name, n=5):
    anime['name_clean'] = anime['name'].str.lower().str.strip()
    input_clean = anime_name.lower().strip()
    matches = get_close_matches(input_clean, anime['name_clean'].tolist(), n=1, cutoff=0.6)
    if not matches:
        return [f"No match found for '{anime_name}'."]
    best_match = matches[0]
    idx = anime[anime['name_clean'] == best_match].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    top = [anime.iloc[i[0]]['name'] for i in sim_scores[1:n+1]]
    return [f"Input: {anime.iloc[idx]['name']}"] + top

import gradio as gr

def recommend_interface(anime_name):
    return recommend(anime_name)

demo = gr.Interface(
    fn=recommend_interface,
    inputs=gr.Textbox(label="Enter Anime Name"),
    outputs=gr.List(label="Recommended Anime"),
    title="Anime Recommendation System",
    description="Simple recommender using cosine similarity on genres, type and episodes."
)

demo.launch()