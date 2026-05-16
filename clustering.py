import pandas as pd
from sklearn.cluster import KMeans


class LibraryClusterer:
    def __init__(self, df: pd.DataFrame, embeddings, num_clusters: int = 7):
        self.df = df.copy()
        self.embeddings = embeddings
        self.num_clusters = num_clusters
        self.kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init="auto")
        self.df["cluster"] = self.kmeans.fit_predict(self.embeddings)
        self.cluster_names = self._build_cluster_names()
        self.df["cluster_name"] = self.df["cluster"].apply(lambda cluster_id: self.cluster_names[cluster_id])

    def _build_cluster_names(self):
        cluster_names = []

        for cluster_id in range(self.num_clusters):
            faculties = self.df[self.df["cluster"] == cluster_id]["Faculty"].dropna()

            if not faculties.empty:
                most_common_faculty = faculties.mode().iloc[0]
                percentage = faculties.value_counts(normalize=True).loc[most_common_faculty] * 100
                cluster_label = f"{most_common_faculty} ({percentage:.1f}%)"
            else:
                cluster_label = "Unknown"

            cluster_names.append(cluster_label)

        return cluster_names

    def get_cluster_summary(self):
        clusters = []

        for cluster_id in range(self.num_clusters):
            cluster_books = self.df[self.df["cluster"] == cluster_id]

            clusters.append({
                "cluster_id": cluster_id,
                "cluster_name": self.cluster_names[cluster_id],
                "total_books": len(cluster_books),
                "sample_titles": cluster_books["Title"].astype(str).head(10).tolist(),
            })

        return {"clusters": clusters}
