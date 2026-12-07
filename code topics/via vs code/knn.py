import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

# Load dataset
df = pd.read_csv('knn_practice_dataset.csv')

# Select features and target
X = df[['study']]
y = df['result']

# Create and train model
knn_model = KNeighborsClassifier()
knn_model.fit(X,y)

# Predict result
pred_result = knn_model.predict(pd.DataFrame({'study' : [10]}))

print(pred_result)