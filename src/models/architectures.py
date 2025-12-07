try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense
except ImportError:
    tf = None
    Sequential = object
    Conv2D = MaxPooling2D = Dropout = Flatten = Dense = object
    print("TensorFlow not found. Architecture definitions unavailable.")

def create_cnn_model(input_shape=(137, 310, 1)):
    """
    Standard Model (referred to as Model 1 in notebook)
    """
    model = Sequential()
    model.add(Conv2D(128, (3, 3), activation='relu', input_shape=input_shape))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    model.add(Conv2D(256, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    model.add(Conv2D(128, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.5))
    model.add(Flatten())
    model.add(Dense(1024, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(1, activation='sigmoid'))
    return model

def build_model_4(input_shape=(137, 310, 1)):
    model = Sequential([
        Conv2D(128, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        Conv2D(256, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        Flatten(),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    return model

def build_model_5(input_shape=(137, 310, 1)):
    model = Sequential([
        Conv2D(96, (11, 11), activation='relu', input_shape=input_shape),
        MaxPooling2D(pool_size=(3, 3)),
        Dropout(0.25),
        Conv2D(256, (5, 5), activation='relu'),
        MaxPooling2D(pool_size=(3, 3)),
        Conv2D(384, (3, 3), activation='relu'),
        Conv2D(384, (3, 3), activation='relu'),
        Conv2D(256, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(3, 3)),
        Dropout(0.25),
        Flatten(),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    return model

def build_model_6(input_shape=(137, 310, 1)):
    model = Sequential([
        Conv2D(96, (11, 11), activation='relu', input_shape=input_shape),
        MaxPooling2D(pool_size=(3, 3)),
        Conv2D(256, (5, 5), activation='relu'),
        MaxPooling2D(pool_size=(3, 3)),
        Dropout(0.25),
        Conv2D(384, (3, 3), activation='relu'),
        Conv2D(384, (3, 3), activation='relu'),
        Conv2D(256, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(3, 3)),
        Dropout(0.25),
        Flatten(),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    return model

def get_all_models():
    return {
        "CNN_Model_1": create_cnn_model,
        "CNN_Model_4": build_model_4,
        "CNN_Model_5": build_model_5,
        "CNN_Model_6": build_model_6
    }
