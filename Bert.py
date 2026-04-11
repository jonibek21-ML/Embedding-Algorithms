from transformers import AutoModel, AutoTokenizer
import torch
from scipy.spatial.distance import cosine
import numpy
from transformers import pipeline


tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModel.from_pretrained("bert-base-uncased")

text1 = "I am going to buy a new phonecase for my new Apple iPhone."
text2 = "Jine was eating a fresh, red apple near the river."

def get_sentence_embedding(text,word):
	inputs = tokenizer(text, return_tensors="pt")
	with torch.no_grad():
		outputs = model(**inputs)
	token_list = tokenizer.tokenize(text)
	word_idx = token_list.index(word.lower()) + 1
	return outputs.last_hidden_state[0][word_idx].numpy()


embed1 = get_sentence_embedding(text1,"apple")
embed2 = get_sentence_embedding(text2,"apple")

similarity = 1 - cosine(embed1, embed2)
print("Similarity: ", similarity)

nlp = pipeline("fill-mask", model="bert-base-uncased")
res1 = nlp("Why did not you buy an [MASK] iPhone ?")
res2 = nlp("I like [MASK] juice because of its taste.")
print("1-", res1[0]["token_str"])
print("2-", res2[0]["token_str"])
