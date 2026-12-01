from tensorflow.keras.preprocessing.text import Tokenizer


def create_tokenizer(train_texts, num_words=10000):
    tokenizer = Tokenizer(
        num_words=num_words,
        oov_token="<OOV>"
    )

    tokenizer.fit_on_texts(train_texts)
    return tokenizer


def text_into_sequences(tokenizer, train_texts, val_texts, test_texts):
    train_sequences = tokenizer.texts_to_sequences(train_texts)
    val_sequences = tokenizer.texts_to_sequences(val_texts)
    test_sequences = tokenizer.texts_to_sequences(test_texts)

    return train_sequences, val_sequences, test_sequences