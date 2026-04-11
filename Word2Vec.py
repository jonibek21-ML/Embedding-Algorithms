"Kerakli Kutubxonalar"
import torch
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

"Text Data"
sentences = [
	"My hometask will be ready in about 2 hours.",
	"Tom has broken his arm, so he is at the hospital now.",
	"You must not be late to lesson, otherwise teacher may punnish you.",
	"I was ill yesterday, therefore I could not come to meeting."
]


preprocessed_data = [simple_preprocess(gap) for gap in sentences]
cbow_model = Word2Vec(sentences=preprocessed_data, vector_size=100, window=5, min_count=1, sg=0)
sg_model = Word2Vec(sentences=preprocessed_data, vector_size=100, window=5, min_count=1, sg=1)
cbow_values = cbow_model.wv.most_similar("teacher", topn=3)
sk_g_values = sg_model.wv.most_similar("teacher", topn=3)



print("	\nCBOW da teacher so'ziga eng yaqin vector qiymatlar:\n")
print("|-----------------------------------|")
for i,j in cbow_values:
	print(f" Word: {i}, Similarity: {np.round(j,2)}")
	print("|-----------------------------------|")
print("	\nSkip-Gramm da teacher so'ziga eng yaqin vector qiymatlar:\n")
print("|-----------------------------------|")
for i,j in sk_g_values:
	print(f" Word: {i}, Similarity: {np.round(j,2)}")
	print("|-----------------------------------|")


"So'zlarni 2d fazodagi kordinatalarini vizual ko'rish"
words = list(cbow_model.wv.index_to_key)
vectors = cbow_model.wv[words]

pca = PCA(n_components=2)
result = pca.fit_transform(vectors)

for i, word in enumerate(words):
    plt.scatter(result[i,0], result[i,1])
    plt.text(result[i,0], result[i,1], word)

plt.show()
