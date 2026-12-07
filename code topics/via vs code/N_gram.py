from sklearn.feature_extraction.text import CountVectorizer

d1 = "the only way to win is fight"
d2 = "so fight "
d3 = "just fight"
d4 = "my name is Eren Yeager"

data = [d1, d2, d3, d4]

obj = CountVectorizer(ngram_range=(2,2))
n_gram_mdl = obj.fit_transform(data)
print(obj.get_feature_names_out(data))
print(n_gram_mdl.toarray())