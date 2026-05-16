import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from data_loader import safe_records
from clustering import LibraryClusterer


RECOMMENDATION_COLUMNS = ["Title", "Author", "Faculty", "Abstract", "Subject Headings"]


class LibraryRecommender:
    def __init__(self, df, embeddings, num_clusters: int = 7):
        self.df = df.copy()
        self.embeddings = embeddings
        self.clusterer = LibraryClusterer(df, embeddings, num_clusters=num_clusters)
        self.clustered_df = self.clusterer.df

    def recommend_by_title(self, title: str, top_n: int = 5):
        if title not in self.clustered_df["Title"].values:
            return {
                "input_title": title,
                "message": "Title not found in dataset",
                "semantic_recommendations": [],
                "cluster_recommendations": [],
            }

        idx = self.clustered_df[self.clustered_df["Title"] == title].index[0]

        return {
            "input_title": title,
            "cluster_name": self.clustered_df.loc[idx, "cluster_name"],
            "semantic_recommendations": self._semantic_recommendations(idx, top_n),
            "cluster_recommendations": self._cluster_recommendations(idx, top_n),
        }

    def _semantic_recommendations(self, idx: int, top_n: int):
        target_embedding = self.embeddings[idx].reshape(1, -1)
        similarities = cosine_similarity(target_embedding, self.embeddings)[0]

        similar_indices = np.argsort(similarities)[::-1]
        similar_indices = [i for i in similar_indices if i != idx][:top_n]

        results_df = self.clustered_df.iloc[similar_indices].copy()
        results_df["Similarity Score"] = [round(float(similarities[i]), 4) for i in similar_indices]

        return safe_records(results_df, RECOMMENDATION_COLUMNS + ["Similarity Score"])

    def _cluster_recommendations(self, idx: int, top_n: int):
        cluster_id = self.clustered_df.loc[idx, "cluster"]
        cluster_books = self.clustered_df[
            (self.clustered_df["cluster"] == cluster_id) &
            (self.clustered_df.index != idx)
        ].head(top_n)

        return safe_records(cluster_books, RECOMMENDATION_COLUMNS + ["cluster_name"])

    def cluster_summary(self):
        return self.clusterer.get_cluster_summary()
