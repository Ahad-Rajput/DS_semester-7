from sklearn.feature_extraction.text import CountVectorizer

d1 = "You can see it Mahoraga"
d2 = "You can see my Curse Technique"
d3 = "the king of curses Ryemon Sukuna"
d4 = "Sukuna is more dangerous than Gojo"

data = [d1, d2, d3, d4]

obj = CountVectorizer()
bg_words = obj.fit_transform(data)
print(obj.get_feature_names_out(data))
print(bg_words.toarray())