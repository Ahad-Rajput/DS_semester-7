from sklearn.feature_extraction.text import CountVectorizer

d1 = "the only way to win is fight"
d2 = "so fight just fight"
d3 = "fight fight fight"
d4 = "my name is Eren Yeager"

data = [d1, d2, d3, d4]

obj = CountVectorizer(binary=True)
mdl = obj.fit_transform(data)
print(obj.get_feature_names_out(data))
print(mdl.toarray())