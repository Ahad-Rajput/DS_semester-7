from sklearn.feature_extraction.text import TfidfVectorizer

d1 = "Yes I got founding Titan Yamir power"
d2 = "Hear me subject of yamir"
d3 = "My name is Eren Yeager"
d4 = "Yes I am Eren Yeager"

data = [d1, d2, d3, d4]

obj = TfidfVectorizer()
tfidf_mdl = obj.fit_transform(data)
print(obj.get_feature_names_out(data))
print(tfidf_mdl.toarray())