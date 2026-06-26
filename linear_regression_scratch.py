import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

df=pd.read_csv("data/USA_Housing.csv")

X=df[["Avg. Area House Age"]].values
y=df[["Price"]].values

X=(X-X.mean())/X.std()

w=0.0
b=0.0

def predict(X,w,b):
    return X*w+b

def compute_cost(X,y,w,b):
    predictions=predict(X,w,b)

    cost= np.mean((predictions-y)**2)
    return cost

learning_rate=0.01

def gradient_descent(X,y,w,b,learning_rate):
    m=len(X)
    predictions=predict(X,w,b)

    dw=(2/m) * np.sum((predictions-y)* X)
    db=(2/m) * np.sum(predictions-y)

    w=w-learning_rate*dw
    b=b-learning_rate*db

    return w,b

epochs= 1000
cost_history=[]

for epoch in range(epochs):
    w,b=gradient_descent(X,y,w,b,learning_rate)

    cost=compute_cost(X,y,w,b)

    cost_history.append(cost)

    if epoch %100==0:
        print(f"Epoch {epoch} Cost: {cost}")

plt.plot(cost_history)
plt.xlabel("epoch")
plt.ylabel("cost(MSE)")
plt.title("cost vs epoch")
plt.show()

predictions = predict(X, w, b)

plt.scatter(X, y, label="Actual")
plt.plot(X, predictions, color="red", label="Prediction")
plt.legend()
plt.show()

model=LinearRegression()
model.fit(X.reshape(-1,1),y)

print("slope from the scratch implementation",w)
print("intercept from the scratch implementation",b)
print("slope from the scikit learn implementation",model.coef_)
print("intercept from the scikit learn implementation",model.intercept_)








