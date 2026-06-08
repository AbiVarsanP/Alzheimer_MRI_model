import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
import joblib

# Dataset paths
train_dir = 'Combined Dataset/train'
test_dir = 'Combined Dataset/test'

# Classes
classes = ['No Impairment', 'Very Mild Impairment', 'Mild Impairment', 'Moderate Impairment']

# Load pre-trained VGG16 model for feature extraction
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
model = Model(inputs=base_model.input, outputs=base_model.output)

# Data generators
train_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    classes=classes,
    shuffle=False
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    classes=classes,
    shuffle=False
)

# Function to extract features
def extract_features(generator, model):
    features = []
    labels = []
    for inputs_batch, labels_batch in generator:
        features_batch = model.predict(inputs_batch)
        features_batch = features_batch.reshape(features_batch.shape[0], -1)
        features.append(features_batch)
        labels.append(labels_batch)
        if len(features) * generator.batch_size >= generator.samples:
            break
    return np.vstack(features), np.vstack(labels)

# Check if balanced features exist
if os.path.exists('train_features_balanced.npy') and os.path.exists('train_labels_balanced.npy'):
    print("Loading saved balanced features and labels...")
    train_features = np.load('train_features_balanced.npy')
    train_labels = np.load('train_labels_balanced.npy')
else:
    print("Extracting features from training data...")
    train_features, train_labels = extract_features(train_generator, model)
    train_labels = np.argmax(train_labels, axis=1)

    # Apply SMOTE to balance the classes
    print("Applying SMOTE for class balancing...")
    smote = SMOTE(random_state=42)
    train_features, train_labels = smote.fit_resample(train_features, train_labels)

    # Save the balanced features and labels
    np.save('train_features_balanced.npy', train_features)
    np.save('train_labels_balanced.npy', train_labels)
    print("Balanced features and labels saved.")

# Train Random Forest on balanced training data only
print("Training Random Forest on balanced training data...")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(train_features, train_labels)

# Save the model
joblib.dump(rf, 'random_forest_cnn_features.pkl')
print("Model saved as random_forest_cnn_features.pkl")

print("Training completed. All 4 classes are balanced in training data.")