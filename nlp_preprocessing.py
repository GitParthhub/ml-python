import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.stem import PorterStemmer
import string
text="Natural Language Processing (NLP) is a fascinating field of Artificial Intelligence that focuses on the interaction between computers and humans through natural language. It involves various techniques such as tokenization, stop word removal, lemmatization, and stemming to process and analyze text data effectively!!!"
print("Original Text:")
print(text)
#Lowercasing
text=text.lower()
#Removing punctuation
text=text.translate(str.maketrans('','',string.punctuation))
#Tokenization
tokens=word_tokenize(text)
#Removing stop words
stop_words=set(stopwords.words('english'))
filtered_tokens=[word for word in tokens if word not in stop_words]
#stemming
stemmer=PorterStemmer()
stemmed_words=[stemmer.stem(word) for word in filtered_tokens]
#Lemmatization
lemmetizer=WordNetLemmatizer()
lemmatized_words=[lemmetizer.lemmatize(word) for word in filtered_tokens]
#print results
print("\nTokens:")
print(tokens)
print("\nFiltered Tokens:")
print(filtered_tokens)
print("\nStemmed Words:")
print(stemmed_words)
print("\nLemmatized Words:")
print(lemmatized_words)