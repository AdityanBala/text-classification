import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_datasets as tfds
import numpy as np

# Load the IMDb movie reviews dataset
dataset, info = tfds.load("imdb_reviews", with_info=True, as_supervised=True, split=['train', 'test'])
train_data, test_data = dataset[0], dataset[1]

# Prepare the data - shuffle, batch, and prefetch
train_data = train_data.shuffle(10000).batch(512).prefetch(tf.data.AUTOTUNE)
test_data = test_data.batch(512).prefetch(tf.data.AUTOTUNE)

# Build the model with a pre-trained text embedding from TensorFlow Hub
model = tf.keras.Sequential([
    hub.KerasLayer("https://tfhub.dev/google/nnlm-en-dim50/2", input_shape=[], dtype=tf.string, trainable=True),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# Compile the model
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Train the model
history = model.fit(train_data,
                    validation_data=test_data,
                    epochs=5)

# Predict on a few test samples
def predict_review(review):
    prediction = model.predict([review])[0][0]
    if prediction > 0.5:
        print("The review is Positive.")
    else:
        print("The review is Negative.")

# Example usage
sample_review = "The movie was fantastic! The characters were well-developed and the story was engaging."
predict_review(sample_review)

sample_review_2 = "The movie was a complete waste of time. The plot was dull and the acting was terrible."
predict_review(sample_review_2)
