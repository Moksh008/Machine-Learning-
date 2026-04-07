import numpy as np 

X = np.array([
    [800,1,10],
    [1000,2,8],
    [1200,2,6],
    [1500,3,5],
    [1800,3,3]
    
])

y= np.array([40,55,65,80,95]).reshape(-1,1)

ones = np.ones((X.shape[0],1))
X_b = np.hstack((ones,X))

thetha = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y)

print(thetha)

X_new=np.array([1,1400,3,4])
price_pred=X_new @ thetha
print(price_pred)