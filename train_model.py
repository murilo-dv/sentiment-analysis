import pandas as pd
import tensorflow as tf
from tensorflow import keras
import numpy as np
import nltk
import pickle
import os
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Download required NLTK data if not already present
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4')

# Ensure output directory exists
os.makedirs('/app/output', exist_ok=True)
os.makedirs('/app/models', exist_ok=True)

print("Starting sentiment analysis model training...")

# Load the preprocessed data
feature_names = ['unique_id', 'asin', 'product_name', 'product_type',
        'helpful', 'rating', 'title', 'date',
        'reviewer', 'reviewer_location', 'review_text']

print("Loading positive reviews...")
data_set_positive = pd.read_xml('./data/books/positive.review', names=feature_names, xpath='./review', encoding='utf-8')
print("Loading negative reviews...")
data_set_negative = pd.read_xml('./data/books/negative.review', names=feature_names, xpath='./review', encoding='utf-8')

data_set_positive['positive'] = 1
data_set_negative['positive'] = 0
all_reviews = pd.concat([data_set_positive, data_set_negative], ignore_index=True)

print(f"Total reviews loaded: {len(all_reviews)}")
print(f"Positive reviews: {len(data_set_positive)}")
print(f"Negative reviews: {len(data_set_negative)}")

# Data preprocessing
def preprocess_text(text):
    if pd.isna(text) or not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    # Remove punctuation
    text = ''.join([char for char in text if char.isalnum() or char == ' '])
    # Tokenization
    tokens = word_tokenize(text)
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return ' '.join(tokens)

print("Preprocessing text data...")
all_reviews['cleaned_review'] = all_reviews['review_text'].apply(preprocess_text)

# Tokenization
print("Tokenizing text...")
tokenizer = keras.preprocessing.text.Tokenizer()
tokenizer.fit_on_texts(all_reviews['cleaned_review'])
X = tokenizer.texts_to_sequences(all_reviews['cleaned_review'])
X = pad_sequences(X, maxlen=1000)

print(f"Vocabulary size: {len(tokenizer.word_index)}")

# Save tokenizer
with open('/app/output/tokenizer.pickle', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
print("Tokenizer saved to /app/output/tokenizer.pickle")

# Split data into train and test sets
y = all_reviews['positive']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# Define the model with best parameters
print("Building model...")
model = keras.Sequential([
    keras.layers.Embedding(len(tokenizer.word_index)+1, 128, input_length=1000),
    keras.layers.LSTM(32),
    keras.layers.Dense(1, activation='sigmoid')
])

# Compile the model
optimizer = keras.optimizers.Adam(learning_rate=0.001)
model.compile(optimizer=optimizer,
              loss='binary_crossentropy',
              metrics=['accuracy'])

print("Model summary:")
model.summary()

# Train the model on the entire training set
print("Starting training...")
history = model.fit(X_train, y_train, 
                   epochs=5, 
                   batch_size=64, 
                   validation_data=(X_test, y_test),
                   verbose=1)

# Evaluate the model on the test set
print("Evaluating model...")
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy:.4f}")
print(f"Test Loss: {loss:.4f}")

# Save the model
model.save("/app/models/sentiment_model.h5")
print("Model saved to /app/models/sentiment_model.h5")

print("Training completed successfully!")