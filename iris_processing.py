import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics
from sklearn.model_selection import train_test_split

data = pd.read_csv("iris_copy.csv")

print(data.head())
print(data.info())

#Data preprocessing - removing blanks, cleaning data, using understandable values 

#replcing all the empty values with NAN 
data.replace("", np.nan, inplace = True) 

#making data numerical value so it can be understood 
data["species"] = data["species"].replace({"setosa":1, "versicolor":2, "virginica":3})


#basic data analaysis 
plt.subplot(221)
plt.scatter(data["petal_length"], data["species"], s = 10, c = "lightblue")
plt.subplot(222)
plt.scatter(data["petal_width"], data["species"], s = 10, c = "lightgrey")
plt.subplot(223)
plt.scatter(data["sepal_length"], data["species"], s = 10, c = "lightpink")
plt.subplot(224)
plt.scatter(data["sepal_width"], data["species"], s = 10, c = "lightgreen")
plt.show()

#machine learning 
Y = data["species"]
X = data.drop("species",axis = 1)
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size = 0.2, random_state = 42)
print(x_train.shape)
print(x_test.shape)

#creating model 
model = DecisionTreeClassifier(max_depth = 3, random_state = 1)

#training the model
model.fit(x_train, y_train)
prediction = model.predict(x_test)
print(f"Accuracy: {metrics.accuracy_score(prediction, y_test)}")