from sklearn import linear_model
import matplotlib.pyplot as plt
import numpy as np

x_data = [5,6,2,10,15,20,7,8]
y_data = [50,55,25,110,150,180,80,90]

print(x_data)
print(y_data)

plt.scatter(x_data, y_data)

# x_data = np.array(x_data).reshape(-1,1)
x_data = np.array(x_data)[:,np.newaxis]

print(x_data)

lin_mdl = linear_model.LinearRegression()

lin_mdl.fit(x_data,y_data)

lin_mdl.predict([[50]])

plt.scatter(x_data, y_data)
plt.plot(x_data, lin_mdl.predict(x_data), color='red')