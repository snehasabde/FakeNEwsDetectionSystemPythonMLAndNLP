#!/usr/bin/env python
# coding: utf-8

# In[24]:


import pandas as pd
import numpy as np
import re
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# In[25]:


# Load Datasets
fake_data = pd.read_csv("Fake.csv")
true_data = pd.read_csv("True.csv")


# In[26]:


fake_data.info()


# In[27]:


true_data.info()


# In[28]:


# Add Labels
fake_data["label"] = 0
true_data["label"] = 1


# In[31]:


# Merge Datasets
data = pd.concat([fake_data, true_data], axis=0)


# In[32]:


# Shuffle Dataset
data = data.sample(frac=1, random_state=42).reset_index(drop=True)


# In[33]:


# Keep Required Columns
data = data[["text", "label"]]


# In[34]:


print("Dataset Shape:", data.shape)
print(data.head())


# In[35]:


# Text Cleaning Function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text


# In[36]:


# Apply Cleaning
data["text"] = data["text"].apply(clean_text)


# In[37]:


# Features and Labels
X = data["text"]
y = data["label"]


# In[38]:


# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# In[39]:



# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# In[40]:


# Model Training
model = LogisticRegression(max_iter=1000)

model.fit(X_train_tfidf, y_train)


# In[41]:


# Prediction
y_pred = model.predict(X_test_tfidf)


# In[42]:


# Evaluation
print("\nAccuracy Score:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# In[45]:


# Custom Prediction Function
def predict_news(news):
    cleaned_news = clean_text(news)

    vectorized_news = vectorizer.transform([cleaned_news])

    prediction = model.predict(vectorized_news)

    if prediction[0] == 0:
        return "Fake News"
    else:
        return "Real News"


# Continuous Testing the Loop
print("\n========== Fake News Detection System ==========")

while True:

    news = input("\nEnter News Article:\n")

    result = predict_news(news)

    print("\nPrediction:", result)

    choice = input(
        "\nDo you want to test another news article? (yes/no): "
    ).lower()

    if choice != "yes":
        print("\nThank you for using Fake News Detection System!")
        break


# In[ ]:




