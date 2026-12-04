from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import joblib


def create_tokenizer(train_texts, num_words=10000):
    tokenizer = Tokenizer(num_words=num_words, 
                          oov_token="<OOV>" )

    tokenizer.fit_on_texts(train_texts)
    return tokenizer


def text_into_sequences(tokenizer, train_texts, val_texts, test_texts):
    train_sequences = tokenizer.texts_to_sequences(train_texts)
    val_sequences = tokenizer.texts_to_sequences(val_texts)
    test_sequences = tokenizer.texts_to_sequences(test_texts)

    return train_sequences, val_sequences, test_sequences


def pad_text_sequences(train_sequences, val_sequences, test_sequences, max_length):
    train_padded = pad_sequences(train_sequences, 
                                 maxlen=max_length, 
                                 padding='post', 
                                 truncating='post' )

    val_padded = pad_sequences(val_sequences, 
                               maxlen=max_length, 
                               padding='post', 
                               truncating='post' )

    test_padded = pad_sequences(test_sequences, 
                                maxlen=max_length, 
                                padding='post', 
                                truncating='post' )

    return train_padded, val_padded, test_padded




def encode_labels(train_labels, val_labels, test_labels, num_classes=6):
    train_encoded = to_categorical(train_labels, num_classes)
    val_encoded = to_categorical(val_labels, num_classes)
    test_encoded = to_categorical(test_labels, num_classes)

    return train_encoded, val_encoded, test_encoded




def calculate_class_weights(labels):
    classes = np.unique(labels)

    weights = compute_class_weight(class_weight='balanced', 
                                   classes=classes, 
                                   y=labels )

    return dict(zip(classes, weights))


def save_preprocessed_data(train_padded, 
                           val_padded, 
                           test_padded, 
                           train_labels, 
                           val_labels, 
                           test_labels,
                           tokenizer,
                           max_length,
                           class_weights,
                           featured_dir,
                           save_model_dir ):
    
    featured_dir.mkdir(parents=True, exist_ok=True)
    save_model_dir.mkdir(parents=True, exist_ok=True)

    # Save preprocessing artifacts
    artifacts = {
        'tokenizer': tokenizer,
        'max_length': max_length,
        'class_weights': class_weights
    }
    # Save sequences
    np.save(featured_dir / 'train_sequences.npy', train_padded)
    np.save(featured_dir / 'val_sequences.npy', val_padded)
    np.save(featured_dir / 'test_sequences.npy', test_padded)

    # Save labels
    np.save(featured_dir / 'train_labels.npy', train_labels)
    np.save(featured_dir / 'val_labels.npy', val_labels)
    np.save(featured_dir / 'test_labels.npy', test_labels)

    joblib.dump(artifacts, save_model_dir / 'tokenizer_artifacts.joblib')