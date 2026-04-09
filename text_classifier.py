import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
data={
    "text":["I Love this movie",
            "This film is terrible",
            "Amazing Acting",
            "I hate this movie"],
            "label":["positive",
                     "negative",
                     "positive",
                     "negative"]
}
df=pd.DataFrame(data)
y=df["label"]
vectorizer=CountVectorizer()
x=vectorizer.fit_transform(df["text"])
x_train,x_text,y_train,y_text=train_test_split(x,y,test_size=0.2)
model=MultinomialNB()
model.fit(x_train,y_train)
prediction=model.predict(vectorizer.transform(["I Like this film"]))
print("Prediction",prediction )